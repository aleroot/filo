#include <catch2/catch_test_macros.hpp>
#include <catch2/matchers/catch_matchers_string.hpp>

#include "core/tools/ApplyPatchTool.hpp"
#include "core/tools/PatchTargets.hpp"
#include "TestSessionContext.hpp"

#include <filesystem>
#include <format>
#include <fstream>
#include <string>
#include <unistd.h>

using namespace core::tools;
using Catch::Matchers::ContainsSubstring;

namespace {

std::string json_args(std::string_view patch, const std::filesystem::path& dir) {
    std::string escaped;
    escaped.reserve(patch.size() + 16);
    for (const char c : patch) {
        if (c == '\\') escaped += "\\\\";
        else if (c == '\n') escaped += "\\n";
        else if (c == '"') escaped += "\\\"";
        else escaped += c;
    }
    return std::format(
        "{{\"patch\":\"{}\",\"working_dir\":\"{}\"}}", escaped, dir.string());
}

std::string read_file(const std::filesystem::path& path) {
    std::ifstream in(path);
    return std::string((std::istreambuf_iterator<char>(in)), {});
}

struct TempDir {
    std::filesystem::path path;
    explicit TempDir(std::string_view name)
        : path(std::filesystem::current_path() / (std::string(name) + std::to_string(getpid()))) {
        std::filesystem::remove_all(path);
        std::filesystem::create_directories(path);
    }
    ~TempDir() { std::filesystem::remove_all(path); }
};

std::string apply(ApplyPatchTool& tool, std::string_view patch, const std::filesystem::path& dir) {
    const auto context = test_support::make_session_context({.primary = dir, .enforce = true});
    return tool.execute(json_args(patch, dir), context);
}

} // namespace

TEST_CASE("Codex apply_patch updates a file by context", "[tools][patch]") {
    TempDir dir("test_artifact_codex_update_");
    const auto file = dir.path / "note.txt";
    { std::ofstream out(file); out << "alpha\nbeta\ngamma\n"; }

    const char* patch =
        "*** Begin Patch\n"
        "*** Update File: note.txt\n"
        "@@\n"
        " alpha\n"
        "-beta\n"
        "+BETA\n"
        " gamma\n"
        "*** End Patch\n";

    ApplyPatchTool tool;
    const auto result = apply(tool, patch, dir.path);
    REQUIRE_THAT(result, ContainsSubstring("success"));
    CHECK(read_file(file) == "alpha\nBETA\ngamma\n");
}

TEST_CASE("Codex apply_patch matches context with trailing whitespace removed", "[tools][patch]") {
    TempDir dir("test_artifact_codex_fuzz_");
    const auto file = dir.path / "note.txt";
    { std::ofstream out(file); out << "alpha \nbeta\n"; }

    const char* patch =
        "*** Begin Patch\n"
        "*** Update File: note.txt\n"
        "@@\n"
        " alpha\n"
        "-beta\n"
        "+BETA\n"
        "*** End Patch\n";

    ApplyPatchTool tool;
    REQUIRE_THAT(apply(tool, patch, dir.path), ContainsSubstring("success"));
    CHECK(read_file(file) == "alpha\nBETA\n");
}

TEST_CASE("Codex apply_patch reports a missing context and does not write", "[tools][patch]") {
    TempDir dir("test_artifact_codex_miss_");
    const auto file = dir.path / "note.txt";
    { std::ofstream out(file); out << "alpha\nbeta\n"; }

    const char* patch =
        "*** Begin Patch\n"
        "*** Update File: note.txt\n"
        "@@\n"
        " nowhere\n"
        "-beta\n"
        "+BETA\n"
        "*** End Patch\n";

    ApplyPatchTool tool;
    const auto result = apply(tool, patch, dir.path);
    REQUIRE_THAT(result, ContainsSubstring("Could not find this context"));
    CHECK(read_file(file) == "alpha\nbeta\n");
}

TEST_CASE("Codex apply_patch rejects a context that matches twice", "[tools][patch]") {
    TempDir dir("test_artifact_codex_ambiguous_");
    const auto file = dir.path / "note.txt";
    { std::ofstream out(file); out << "same\nsame\n"; }

    const char* patch =
        "*** Begin Patch\n"
        "*** Update File: note.txt\n"
        "@@\n"
        "-same\n"
        "+other\n"
        "*** End Patch\n";

    ApplyPatchTool tool;
    REQUIRE_THAT(apply(tool, patch, dir.path), ContainsSubstring("more than once"));
    CHECK(read_file(file) == "same\nsame\n");
}

TEST_CASE("Codex apply_patch adds, moves, and deletes", "[tools][patch]") {
    TempDir dir("test_artifact_codex_files_");
    { std::ofstream out(dir.path / "old.txt"); out << "hello\nworld\n"; }
    { std::ofstream out(dir.path / "gone.txt"); out << "bye\n"; }

    const char* patch =
        "*** Begin Patch\n"
        "*** Add File: created.txt\n"
        "+fresh\n"
        "*** Update File: old.txt\n"
        "*** Move to: nested/new.txt\n"
        "@@\n"
        " hello\n"
        "-world\n"
        "+there\n"
        "*** Delete File: gone.txt\n"
        "*** End Patch\n";

    ApplyPatchTool tool;
    const auto result = apply(tool, patch, dir.path);
    REQUIRE_THAT(result, ContainsSubstring("success"));
    CHECK(read_file(dir.path / "created.txt") == "fresh\n");
    CHECK(read_file(dir.path / "nested" / "new.txt") == "hello\nthere\n");
    CHECK_FALSE(std::filesystem::exists(dir.path / "old.txt"));
    CHECK_FALSE(std::filesystem::exists(dir.path / "gone.txt"));
}

TEST_CASE("A unified diff with miscounted hunks is recounted and applies", "[tools][patch]") {
    TempDir dir("test_artifact_bad_hunk_");
    const auto file = dir.path / "note.txt";
    { std::ofstream out(file); out << "alpha\nbeta\ngamma\n\ndelta\n"; }

    // Counts that agree with no body, a blank context line whose space was
    // lost, and a blank line after the hunk: what models write by hand.
    const char* patch =
        "--- a/note.txt\n"
        "+++ b/note.txt\n"
        "@@ -1,2 +1,2 @@\n"
        " alpha\n"
        "-beta\n"
        "+BETA\n"
        " gamma\n"
        "\n"
        " delta\n"
        "\n";

    ApplyPatchTool tool;
    const auto result = apply(tool, patch, dir.path);
    REQUIRE_THAT(result, ContainsSubstring("\"success\":true"));
    CHECK(read_file(file) == "alpha\nBETA\ngamma\n\ndelta\n");
}

TEST_CASE("A recounted hunk whose context does not match still fails", "[tools][patch]") {
    TempDir dir("test_artifact_bad_hunk_context_");
    const auto file = dir.path / "note.txt";
    { std::ofstream out(file); out << "alpha\nbeta\ngamma\n"; }

    const char* patch =
        "--- a/note.txt\n"
        "+++ b/note.txt\n"
        "@@ -1,7 +1,7 @@\n"
        " alpha\n"
        "-zeta\n"
        "+ZETA\n"
        " gamma\n";

    ApplyPatchTool tool;
    const auto result = apply(tool, patch, dir.path);
    REQUIRE_THAT(result, ContainsSubstring("Patch failed: "));
    // The error says why, not only that it failed.
    CHECK_THAT(result, ContainsSubstring("do not match the file"));
    CHECK(read_file(file) == "alpha\nbeta\ngamma\n");
}

TEST_CASE("A unified diff with bare @@ hunks applies by its context", "[tools][patch]") {
    TempDir dir("test_artifact_bare_hunk_");
    const auto file = dir.path / "catalogue.hpp";
    {
        std::ofstream out(file);
        out << "#include <cstddef>\n#include <optional>\n\nnamespace core {\n\nstruct Row {\n"
               "    int ordinal = 0;\n};\n\n} // namespace core\n";
    }

    // As a model wrote it: patch(1) answered only "can't seem to find a patch".
    const char* patch =
        "--- a/catalogue.hpp\n"
        "+++ b/catalogue.hpp\n"
        "@@\n"
        " #include <cstddef>\n"
        "+#include <filesystem>\n"
        " #include <optional>\n"
        "@@ struct Row\n"
        "     int ordinal = 0;\n"
        "+    int scope = 0;\n"
        " };\n"
        "\n";

    ApplyPatchTool tool;
    const auto result = apply(tool, patch, dir.path);
    REQUIRE_THAT(result, ContainsSubstring(R"("success":true)"));
    CHECK(read_file(file)
          == "#include <cstddef>\n#include <filesystem>\n#include <optional>\n\nnamespace core {\n\n"
             "struct Row {\n    int ordinal = 0;\n    int scope = 0;\n};\n\n} // namespace core\n");
}

TEST_CASE("A bare @@ hunk whose context matches twice is refused", "[tools][patch]") {
    TempDir dir("test_artifact_bare_hunk_twice_");
    const auto file = dir.path / "note.txt";
    { std::ofstream out(file); out << "same\nsame\n"; }

    ApplyPatchTool tool;
    const auto result = apply(tool, "--- a/note.txt\n+++ b/note.txt\n@@\n-same\n+other\n", dir.path);
    REQUIRE_THAT(result, ContainsSubstring("more than once"));
    CHECK(read_file(file) == "same\nsame\n");
}

TEST_CASE("unified_diff_as_envelope converts only diffs with unnumbered hunks", "[tools][patch]") {
    using core::tools::unified_diff_as_envelope;
    // Numbered hunks stay with patch(1), which places them by line number.
    CHECK_FALSE(unified_diff_as_envelope("--- a/x\n+++ b/x\n@@ -1,2 +1,2 @@\n a\n-b\n+c\n"));
    CHECK_FALSE(unified_diff_as_envelope("*** Begin Patch\n*** Update File: x\n@@\n-a\n+b\n*** End Patch\n"));

    // Adds, renames and git headers; the blank line after a body is
    // dropped, the one inside it is an empty context line.
    const auto envelope = unified_diff_as_envelope(
        "diff --git a/x b/y\nindex 1..2 100644\n--- a/x\n+++ b/y\n@@\n a\n\n-b\n+c\n\n"
        "--- /dev/null\n+++ b/new.txt\n@@\n+one\n+two\n");
    REQUIRE(envelope);
    CHECK(*envelope
          == "*** Begin Patch\n*** Update File: x\n*** Move to: y\n@@\n a\n \n-b\n+c\n"
             "*** Add File: new.txt\n+one\n+two\n*** End Patch\n");

    // What an envelope cannot carry safely stays with patch(1), which
    // refuses it with a reason: a deletion (its removed lines would go
    // unchecked), a numbered hunk beside a bare one (its line number tells
    // repeated context apart), a missing final newline, and a body line
    // that reads as a second header for the same file.
    CHECK_FALSE(unified_diff_as_envelope("--- a/old.txt\n+++ /dev/null\n@@\n-bye\n"));
    CHECK_FALSE(unified_diff_as_envelope(
        "--- a/x\n+++ b/x\n@@\n a\n-b\n+c\n--- a/y\n+++ b/y\n@@ -1 +1 @@\n-d\n+e\n"));
    CHECK_FALSE(unified_diff_as_envelope(
        "--- a/x\n+++ b/x\n@@\n a\n-b\n+c\n\\ No newline at end of file\n"));
    CHECK_FALSE(unified_diff_as_envelope(
        "--- a/x\n+++ b/x\n@@\n a\n--- a/x\n+++ b/x\n c\n"));
    CHECK_FALSE(unified_diff_as_envelope(
        "--- a/x\n+++ b/x\n@@\n a\n--- x\n+++ y\n c\n"));

    // A body cut short by a removed "-- x" line is not converted in part.
    CHECK_FALSE(unified_diff_as_envelope("--- a/x\n+++ b/x\n@@\n a\n--- removed\n+b\n c\n"));
}

TEST_CASE("Hunk recounting leaves correct and malformed hunks alone", "[tools][patch]") {
    const std::string correct =
        "--- a/x\n+++ b/x\n@@ -1,2 +1,2 @@ fn\n a\n-b\n+c\n";
    CHECK(core::tools::repair_unified_hunk_counts(correct) == correct);

    const std::string crlf = "--- a/x\r\n+++ b/x\r\n@@ -3 +3,9 @@\r\n a\r\n-b\r\n+c\r\n";
    CHECK(core::tools::repair_unified_hunk_counts(crlf)
          == "--- a/x\r\n+++ b/x\r\n@@ -3,2 +3,2 @@\r\n a\r\n-b\r\n+c\r\n");

    // No line numbers: nothing to recount from, so it is left to patch(1).
    const std::string bare = "--- a/x\n+++ b/x\n@@\n a\n-b\n+c\n";
    CHECK(core::tools::repair_unified_hunk_counts(bare) == bare);

    // A removed "-- x" line looks like a file header and a context line
    // without its space looks like trailing text: recounting would cut the
    // hunk short there, so such a patch is left to be refused.
    const std::string dashes = "--- a/x\n+++ b/x\n@@ -1,9 +1,9 @@\n a\n--- removed\n+b\n c\n";
    CHECK(core::tools::repair_unified_hunk_counts(dashes) == dashes);
    const std::string unspaced = "--- a/x\n+++ b/x\n@@ -1,9 +1,9 @@\n a\n-b\n+c\nd\n e\n";
    CHECK(core::tools::repair_unified_hunk_counts(unspaced) == unspaced);
    const std::string last_dashes = "--- a/x\n+++ b/x\n@@ -1,9 +1,9 @@\n a\n+b\n--- removed\n";
    CHECK(core::tools::repair_unified_hunk_counts(last_dashes) == last_dashes);
    // Recounted to no old line at all: nothing would anchor it but its number.
    const std::string unanchored = "--- a/x\n+++ b/x\n@@ -7,3 +7,4 @@\n+b\n";
    CHECK(core::tools::repair_unified_hunk_counts(unanchored) == unanchored);
    // A number no file has is not a hunk header, and is never parsed.
    const std::string huge = "--- a/x\n+++ b/x\n@@ -4294967296,1 +1,1 @@\n a\n";
    CHECK(core::tools::repair_unified_hunk_counts(huge) == huge);
    CHECK_THAT(*core::tools::unified_diff_diagnostic(huge), ContainsSubstring("not '@@ -old +new @@'"));

    // Text after the last hunk, such as a stray closing tag, is kept as is.
    CHECK(core::tools::repair_unified_hunk_counts("--- a/x\n+++ b/x\n@@ -1,5 +1,5 @@\n a\n-b\n+c\n</invoke>\n")
          == "--- a/x\n+++ b/x\n@@ -1,2 +1,2 @@\n a\n-b\n+c\n</invoke>\n");

    // Several files: each hunk is recounted up to the next file's header.
    const std::string two =
        "--- a/x\n+++ b/x\n@@ -1,5 +1,5 @@\n a\n-b\n+c\n\ndiff --git a/y b/y\n"
        "--- a/y\n+++ b/y\n@@ -2 +2 @@\n-d\n+e\n f\n";
    CHECK(core::tools::repair_unified_hunk_counts(two)
          == "--- a/x\n+++ b/x\n@@ -1,2 +1,2 @@\n a\n-b\n+c\ndiff --git a/y b/y\n"
             "--- a/y\n+++ b/y\n@@ -2,2 +2,2 @@\n-d\n+e\n f\n");
}

TEST_CASE("A fenced envelope and a git unified diff both apply", "[tools][patch]") {
    TempDir dir("test_artifact_codex_providers_");
    {
        std::ofstream out(dir.path / "note.txt");
        out << "alpha\nbeta\ngamma\n";
    }
    {
        std::ofstream out(dir.path / "other.txt");
        out << "one\ntwo\n";
    }

    const char* fenced =
        "```diff\n"
        "*** Begin Patch\n"
        "*** Update File: note.txt\n"
        "@@\n"
        " alpha\n"
        "-beta\n"
        "+BETA\n"
        " gamma\n"
        "*** End Patch\n"
        "```\n";
    ApplyPatchTool tool;
    REQUIRE_THAT(apply(tool, fenced, dir.path), ContainsSubstring("success"));
    CHECK(read_file(dir.path / "note.txt") == "alpha\nBETA\ngamma\n");

    const char* git_diff =
        "diff --git a/other.txt b/other.txt\n"
        "index 1111111..2222222 100644\n"
        "--- a/other.txt\n"
        "+++ b/other.txt\n"
        "@@ -1,2 +1,2 @@\n"
        " one\n"
        "-two\n"
        "+TWO\n";
    REQUIRE_THAT(apply(tool, git_diff, dir.path), ContainsSubstring("success"));
    CHECK(read_file(dir.path / "other.txt") == "one\nTWO\n");
}

TEST_CASE("patch_target_paths reads Codex file operations and not unified headers", "[tools][patch]") {
    const auto paths = patch_target_paths(
        "*** Begin Patch\n"
        "*** Add File: created.txt\n"
        "+x\n"
        "*** Update File: old.txt\n"
        "*** Move to: nested/new.txt\n"
        "*** Delete File: gone.txt\n"
        "--- not-a-header\n"
        "*** End Patch\n");
    CHECK(paths == std::vector<std::string>{
        "created.txt", "old.txt", "nested/new.txt", "gone.txt"});
}

TEST_CASE("apply_patch shows the diff it wrote, so the file need not be read again", "[tools][patch]") {
    TempDir dir("test_artifact_patch_diff_");
    { std::ofstream out(dir.path / "note.txt"); out << "alpha\nbeta\ngamma\n"; }
    { std::ofstream out(dir.path / "old.txt"); out << "one\ntwo\n"; }
    { std::ofstream out(dir.path / "gone.txt"); out << "bye\n"; }

    const char* patch =
        "*** Begin Patch\n"
        "*** Update File: note.txt\n"
        "@@\n"
        " alpha\n"
        "-beta\n"
        "+BETA\n"
        " gamma\n"
        "*** Update File: old.txt\n"
        "*** Move to: new.txt\n"
        "@@\n"
        " one\n"
        "-two\n"
        "+TWO\n"
        "*** Add File: added.txt\n"
        "+fresh\n"
        "*** Delete File: gone.txt\n"
        "*** End Patch\n";

    ApplyPatchTool tool;
    const auto result = apply(tool, patch, dir.path);
    REQUIRE_THAT(result, ContainsSubstring(R"("success":true)"));
    CHECK_THAT(result, ContainsSubstring(R"(--- a/note.txt\n+++ b/note.txt\n@@ -1,3 +1,3 @@\n alpha\n-beta\n+BETA\n gamma\n)"));
    // A move is diffed against the file it came from, not shown whole.
    CHECK_THAT(result, ContainsSubstring(R"(+++ b/new.txt\n@@ -1,2 +1,2 @@\n one\n-two\n+TWO\n)"));
    // Created and deleted files: their text is already in the patch.
    CHECK_THAT(result, !ContainsSubstring("+fresh"));
    CHECK_THAT(result, !ContainsSubstring("-bye"));
    CHECK_THAT(result, !ContainsSubstring("diff_omitted"));
}

TEST_CASE("apply_patch shows the diff a unified patch produced where it landed", "[tools][patch]") {
    TempDir dir("test_artifact_patch_unified_diff_");
    { std::ofstream out(dir.path / "a.txt"); out << "zero\nalpha\nbeta\ngamma\n"; }

    // The hunk claims line 1; patch(1) finds it one line lower.
    const char* patch =
        "--- a/a.txt\n"
        "+++ b/a.txt\n"
        "@@ -1,3 +1,3 @@\n"
        " alpha\n"
        "-beta\n"
        "+BETA\n"
        " gamma\n";

    ApplyPatchTool tool;
    const auto result = apply(tool, patch, dir.path);
    REQUIRE_THAT(result, ContainsSubstring(R"("success":true)"));
    CHECK_THAT(result, ContainsSubstring(R"(@@ -1,4 +1,4 @@\n zero\n alpha\n-beta\n+BETA\n gamma\n)"));
    CHECK(read_file(dir.path / "a.txt") == "zero\nalpha\nBETA\ngamma\n");
}

TEST_CASE("apply_patch names a modified file it cannot show", "[tools][patch]") {
    TempDir dir("test_artifact_patch_diff_omitted_");
    {
        std::ofstream out(dir.path / "big.txt");
        for (int i = 0; i < 60000; ++i) out << "line " << i << "\n";
    }

    const char* patch =
        "*** Begin Patch\n"
        "*** Update File: big.txt\n"
        "@@\n"
        "-line 5\n"
        "+LINE 5\n"
        "*** End Patch\n";

    ApplyPatchTool tool;
    const auto result = apply(tool, patch, dir.path);
    REQUIRE_THAT(result, ContainsSubstring(R"("success":true)"));
    CHECK_THAT(result, ContainsSubstring(R"("diff_omitted":"No diff for big.txt: too large)"));
    CHECK_THAT(result, !ContainsSubstring(R"("diff":)"));
}
