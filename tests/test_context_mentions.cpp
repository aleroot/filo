#include <catch2/catch_test_macros.hpp>
#include <catch2/matchers/catch_matchers_string.hpp>

#include "core/context/ContextMentions.hpp"
#include "core/context/MentionPathUtils.hpp"

#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

namespace fs = std::filesystem;

namespace {

fs::path make_temp_dir(const std::string& label) {
    const auto stamp = std::to_string(static_cast<long long>(std::rand()));
    fs::path path = fs::temp_directory_path() / (label + "_" + stamp);
    fs::create_directories(path);
    return path;
}

void write_text(const fs::path& path, const std::string& text) {
    fs::create_directories(path.parent_path());
    std::ofstream out(path);
    out << text;
}

} // namespace

TEST_CASE("Context mentions expand file contents with line numbers", "[context]") {
    const fs::path sandbox = make_temp_dir("filo_context_file");
    write_text(sandbox / "src" / "main.cpp", "int main() {\n  return 0;\n}\n");

    const std::string expanded =
        core::context::expand_mentions("Inspect @src/main.cpp please", sandbox);

    REQUIRE_THAT(expanded, Catch::Matchers::ContainsSubstring("[Context for src/main.cpp]"));
    REQUIRE_THAT(expanded, Catch::Matchers::ContainsSubstring("1 | int main() {"));
    REQUIRE_THAT(expanded, Catch::Matchers::ContainsSubstring("2 |   return 0;"));

    fs::remove_all(sandbox);
}

TEST_CASE("Context mentions support quoted paths and ignore email addresses", "[context]") {
    const fs::path sandbox = make_temp_dir("filo_context_quotes");
    write_text(sandbox / "notes" / "debug log.txt", "trace line\n");

    const std::string expanded = core::context::expand_mentions(
        R"(Mail test@example.com and inspect @"notes/debug log.txt")",
        sandbox);

    REQUIRE_THAT(expanded, Catch::Matchers::ContainsSubstring("test@example.com"));
    REQUIRE_THAT(expanded, Catch::Matchers::ContainsSubstring("[Context for notes/debug log.txt]"));

    fs::remove_all(sandbox);
}

TEST_CASE("Context mentions expand shell-escaped absolute paths from drag-drop", "[context]") {
    const fs::path sandbox = make_temp_dir("filo_context_drag");
    const fs::path external_file = sandbox / "external folder" / "report (v1).txt";
    write_text(external_file, "dragdrop line\n");

    const std::string escaped =
        core::context::escape_unquoted_mention_path(external_file.string());
    const std::string expanded = core::context::expand_mentions(
        "Inspect @" + escaped + " please",
        fs::current_path());

    REQUIRE_THAT(
        expanded,
        Catch::Matchers::ContainsSubstring("[Context for " + external_file.string() + "]"));
    REQUIRE_THAT(expanded, Catch::Matchers::ContainsSubstring("1 | dragdrop line"));

    fs::remove_all(sandbox);
}

TEST_CASE("Context mentions report explicit absolute paths", "[context][workspace]") {
    const fs::path sandbox = make_temp_dir("filo_context_grant");
    const fs::path external_dir = sandbox / "external folder";
    const fs::path external_file = external_dir / "report.txt";
    write_text(external_file, "grant me\n");

    const auto expanded = core::context::expand_prompt(
        "Inspect @" + core::context::escape_unquoted_mention_path(external_dir.string()),
        fs::current_path());

    REQUIRE(expanded.explicit_path_mentions == std::vector<fs::path>{external_dir});

    const auto relative = core::context::expand_prompt("Inspect @report.txt", external_dir);
    REQUIRE(relative.explicit_path_mentions.empty());

    fs::remove_all(sandbox);
}

TEST_CASE("Context mentions expand directories, preserve punctuation, and truncate large files", "[context]") {
    const fs::path sandbox = make_temp_dir("filo_context_dir");
    write_text(sandbox / "docs" / "README.md", "hello world from filo\n");
    write_text(sandbox / "big.txt", "0123456789abcdef");

    const auto options = core::context::MentionExpansionOptions{
        .max_file_bytes = 8,
        .max_directory_entries = 8
    };

    const std::string expanded = core::context::expand_mentions(
        "Look at @docs, then @big.txt.",
        sandbox,
        options);

    REQUIRE_THAT(expanded, Catch::Matchers::ContainsSubstring("Directory listing:"));
    REQUIRE_THAT(expanded, Catch::Matchers::ContainsSubstring("README.md"));
    REQUIRE_THAT(expanded, Catch::Matchers::ContainsSubstring("[truncated after 8 bytes]"));
    REQUIRE_THAT(expanded, Catch::Matchers::ContainsSubstring("[/Context]."));

    fs::remove_all(sandbox);
}

TEST_CASE("Context mentions pin image bytes for durable conversation replay", "[context][image]") {
    const fs::path sandbox = make_temp_dir("filo_context_image");
    const fs::path image = sandbox / "screenshots" / "error.png";
    write_text(image, "png-bytes");

    const auto expanded = core::context::expand_prompt(
        R"(Please inspect @"screenshots/error.png".)",
        sandbox);

    REQUIRE_THAT(
        expanded.display_text,
        Catch::Matchers::ContainsSubstring("[Attached image: screenshots/error.png]."));
    REQUIRE(expanded.content_parts.size() == 3);
    REQUIRE(expanded.content_parts[0].type == core::llm::ContentPartType::Text);
    REQUIRE(expanded.content_parts[1].type == core::llm::ContentPartType::Image);
    REQUIRE(expanded.content_parts[1].path == image.string());
    REQUIRE(expanded.content_parts[1].url == "data:image/png;base64,cG5nLWJ5dGVz");
    REQUIRE(expanded.content_parts[2].text == ".");

    const std::string text_only = core::context::expand_mentions(
        R"(Please inspect @"screenshots/error.png".)",
        sandbox);
    REQUIRE(text_only == "Please inspect .");

    fs::remove_all(sandbox);
}

TEST_CASE("Context mentions attach video files without inlining binary content", "[context][video]") {
    const fs::path sandbox = make_temp_dir("filo_context_video");
    const fs::path video = sandbox / "recordings" / "flow.mp4";
    write_text(video, "mp4-bytes");

    const auto expanded = core::context::expand_prompt(
        R"(Please inspect @"recordings/flow.mp4".)",
        sandbox);

    REQUIRE_THAT(
        expanded.display_text,
        Catch::Matchers::ContainsSubstring("[Attached video: recordings/flow.mp4]."));
    REQUIRE(expanded.content_parts.size() == 3);
    REQUIRE(expanded.content_parts[0].type == core::llm::ContentPartType::Text);
    REQUIRE(expanded.content_parts[1].type == core::llm::ContentPartType::Video);
    REQUIRE(expanded.content_parts[1].path == video.string());
    REQUIRE_THAT(expanded.content_parts[1].mime_type, Catch::Matchers::StartsWith("video/"));
    REQUIRE(expanded.content_parts[2].text == ".");

    const std::string text_only = core::context::expand_mentions(
        R"(Please inspect @"recordings/flow.mp4".)",
        sandbox);
    REQUIRE(text_only == "Please inspect .");

    fs::remove_all(sandbox);
}

TEST_CASE("Context mentions detect the active unquoted mention under the cursor", "[context]") {
    const auto mention = core::context::find_active_mention("Inspect @src/ma please", 15);
    REQUIRE(mention.has_value());
    REQUIRE(mention->raw_path == "src/ma");
    REQUIRE_FALSE(mention->quoted);
}

TEST_CASE("Context mentions detect quoted mentions while typing", "[context]") {
    const auto mention = core::context::find_active_mention(
        R"(Inspect @"notes/debug l)",
        std::string_view{R"(Inspect @"notes/debug l)"}.size());
    REQUIRE(mention.has_value());
    REQUIRE(mention->raw_path == "notes/debug l");
    REQUIRE(mention->quoted);
}

TEST_CASE("Context mentions detect shell-escaped mentions while typing", "[context]") {
    const std::string input = R"(Inspect @/tmp/external\ file.txt please)";
    const auto mention = core::context::find_active_mention(
        input,
        input.find(" please"));
    REQUIRE(mention.has_value());
    REQUIRE(mention->raw_path == "/tmp/external file.txt");
    REQUIRE_FALSE(mention->quoted);
}

TEST_CASE("Context mentions keep literal backslashes in unquoted mentions", "[context]") {
    const std::string input = R"(Inspect @C:\Users\alice\file.txt now)";
    const auto mention = core::context::find_active_mention(
        input,
        input.find(" now"));
    REQUIRE(mention.has_value());
    REQUIRE(mention->raw_path == R"(C:\Users\alice\file.txt)");
    REQUIRE_FALSE(mention->quoted);
}

TEST_CASE("Context mentions keep reserved subagent tags untouched", "[context]") {
    const fs::path sandbox = make_temp_dir("filo_context_subagent_tag");

    const std::string expanded =
        core::context::expand_mentions("Please ask @general to research this.", sandbox);

    REQUIRE_THAT(expanded, Catch::Matchers::ContainsSubstring("@general"));
    REQUIRE_THAT(expanded, Catch::Matchers::ContainsSubstring("research this."));
    REQUIRE_FALSE(expanded.find("[Context for general]") != std::string::npos);

    fs::remove_all(sandbox);
}

TEST_CASE("Context mentions keep unresolved bare mentions as plain text", "[context]") {
    const fs::path sandbox = make_temp_dir("filo_context_handle");

    const std::string expanded = core::context::expand_mentions(
        "Thanks @augustas, see @missing/file.txt. And @\"no such.txt\"",
        sandbox);

    REQUIRE_THAT(expanded, Catch::Matchers::StartsWith(
        "Thanks @augustas, see @missing/file.txt. And "));
    REQUIRE_FALSE(expanded.find("[Context for augustas]") != std::string::npos);
    REQUIRE_FALSE(expanded.find("[Context for missing/file.txt]") != std::string::npos);
    REQUIRE_THAT(expanded, Catch::Matchers::ContainsSubstring(
        "[Context for no such.txt]\nError: path not found."));

    fs::remove_all(sandbox);
}

TEST_CASE("Context mentions do not treat emails as active mentions", "[context]") {
    const auto mention = core::context::find_active_mention("mail test@example.com", 21);
    REQUIRE_FALSE(mention.has_value());
}

TEST_CASE("Context mention completion wraps paths with spaces", "[context]") {
    const std::string input = "Inspect @not";
    const auto mention = core::context::find_active_mention(input, input.size());
    REQUIRE(mention.has_value());

    const auto completed = core::context::apply_mention_completion(
        input, *mention, "notes/debug log.txt");

    REQUIRE(completed.text == R"(Inspect @"notes/debug log.txt")");
    REQUIRE(completed.cursor == completed.text.size());
}

TEST_CASE("Context mention completion keeps directory quotes open for continued typing", "[context]") {
    const std::string input = R"(Inspect @"notes/de)";
    const auto mention = core::context::find_active_mention(input, input.size());
    REQUIRE(mention.has_value());

    const auto completed = core::context::apply_mention_completion(
        input, *mention, "notes/debug log/");

    REQUIRE(completed.text == R"(Inspect @"notes/debug log/)");
    REQUIRE(completed.cursor == completed.text.size());
}

TEST_CASE("scan_mentions finds the tokens a sent prompt expands, outside code",
          "[context][mentions]") {
    const std::string input =
        R"(read @src/a.cpp, then @"my notes.txt" and mail a@b.com `@skip` @)";
    const auto mentions = core::context::scan_mentions(input);
    REQUIRE(mentions.size() == 2);

    CHECK(mentions[0].raw_path == "src/a.cpp");
    CHECK(input.substr(mentions[0].begin, mentions[0].end - mentions[0].begin) == "@src/a.cpp");
    CHECK(input[mentions[0].token_end - 1] == ',');  // punctuation is not the path
    CHECK_FALSE(mentions[0].quoted);

    CHECK(mentions[1].raw_path == "my notes.txt");
    CHECK(mentions[1].quoted);
    CHECK(input.substr(mentions[1].begin, mentions[1].end - mentions[1].begin)
          == R"(@"my notes.txt")");
}

TEST_CASE("classify_mention decides what a mention attaches, as expand_prompt does",
          "[context][mentions]") {
    const auto root = make_temp_dir("filo_classify_mention");
    const auto workspace = root / "workspace";
    write_text(workspace / "src" / "a.cpp", "int main() {}\n");
    write_text(workspace / "shot.png", "x");
    write_text(root / "outside.txt", "x");

    const auto classify = [&](std::string_view prompt) {
        const auto mentions = core::context::scan_mentions(prompt);
        REQUIRE(mentions.size() == 1);
        return core::context::classify_mention(mentions.front(), workspace);
    };
    using core::context::MentionTarget;
    CHECK(classify("@src/a.cpp") == MentionTarget::File);
    CHECK(classify("@src") == MentionTarget::Directory);
    CHECK(classify("@shot.png") == MentionTarget::Image);
    CHECK(classify("@../outside.txt") == MentionTarget::OutOfScope);
    CHECK(classify("@here") == MentionTarget::Prose);
    CHECK(classify("@explore") == MentionTarget::Subagent);
    CHECK(classify(R"(@"missing.txt")") == MentionTarget::Missing);

    CHECK(core::context::attaches_content(MentionTarget::Image));
    CHECK_FALSE(core::context::attaches_content(MentionTarget::Missing));

    // The sent prompt agrees: prose stays verbatim, a file is expanded.
    const auto expanded = core::context::expand_mentions("@here look at @src/a.cpp", workspace);
    CHECK(expanded.starts_with("@here look at "));
    CHECK(expanded.find("int main()") != std::string::npos);

    fs::remove_all(root);
}

TEST_CASE("Context mentions attach audio files without inlining binary content", "[context][audio]") {
    const fs::path sandbox = make_temp_dir("filo_context_audio");
    for (const auto& [name, mime] : {std::pair{"call.wav", "audio/wav"}, std::pair{"memo.mp3", "audio/mpeg"},
                                     std::pair{"note.m4a", "audio/mp4"}, std::pair{"clip.ogg", "audio/ogg"}}) {
        const fs::path audio = sandbox / "audio" / name;
        write_text(audio, "audio-bytes");
        const auto expanded = core::context::expand_prompt(
            std::string(R"(Listen to @"audio/)") + name + R"(".)", sandbox);
        INFO(name);
        CHECK_THAT(expanded.display_text,
                   Catch::Matchers::ContainsSubstring(std::string("[Attached audio: audio/") + name + "]."));
        REQUIRE(expanded.content_parts.size() == 3);
        CHECK(expanded.content_parts[1].type == core::llm::ContentPartType::Audio);
        CHECK(expanded.content_parts[1].path == audio.string());
        CHECK(expanded.content_parts[1].mime_type == mime);
        CHECK(expanded.content_parts[2].text == ".");
    }
    // A .webm is still a video.
    write_text(sandbox / "screen.webm", "webm-bytes");
    const auto webm = core::context::expand_prompt(R"(See @"screen.webm")", sandbox);
    REQUIRE(webm.content_parts.size() == 2);
    CHECK(webm.content_parts[1].type == core::llm::ContentPartType::Video);

    fs::remove_all(sandbox);
}
