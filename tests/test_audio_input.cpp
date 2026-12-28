#include <catch2/catch_test_macros.hpp>
#include <catch2/matchers/catch_matchers_string.hpp>

#include "core/llm/AudioInput.hpp"
#include "core/llm/ModelRegistry.hpp"
#include "core/llm/Models.hpp"
#include "core/llm/protocols/DashScopeProtocol.hpp"
#include "core/llm/protocols/GeminiAntigravityProtocol.hpp"
#include "core/llm/protocols/GeminiProtocol.hpp"
#include "core/llm/protocols/MimoProtocol.hpp"
#include "core/llm/protocols/MistralProtocol.hpp"
#include "core/llm/protocols/OpenAIProtocol.hpp"
#include "core/utils/Base64.hpp"

#include <chrono>
#include <filesystem>
#include <format>
#include <fstream>
#include <string>

using namespace core::llm;
using namespace core::llm::protocols;
using Catch::Matchers::ContainsSubstring;

namespace {

struct Recordings {
    std::filesystem::path root;
    Recordings() {
        root = std::filesystem::temp_directory_path()
            / std::format("filo-audio-input-{}", std::chrono::steady_clock::now().time_since_epoch().count());
        std::filesystem::create_directories(root);
    }
    ~Recordings() { std::error_code ec; std::filesystem::remove_all(root, ec); }
    [[nodiscard]] std::string write(std::string_view name, std::string_view bytes) const {
        const auto path = root / name;
        std::ofstream(path, std::ios::binary | std::ios::trunc) << bytes;
        return path.string();
    }
    /// A file of @p size bytes that takes no disk space.
    [[nodiscard]] std::string sparse(std::string_view name, std::uintmax_t size) const {
        const auto path = write(name, "");
        std::filesystem::resize_file(path, size);
        return path;
    }
};

[[nodiscard]] ChatRequest listen_to(std::string model, std::vector<ContentPart> parts) {
    ChatRequest req;
    req.model = std::move(model);
    req.messages.push_back(Message{.role = "user", .content_parts = std::move(parts)});
    return req;
}

const std::string kBytes = "RIFF0000WAVE";
const std::string kBase64 = core::utils::Base64::encode(kBytes);

} // namespace

TEST_CASE("Audio formats are recognized under their common spellings", "[audio]") {
    CHECK(audio_format_from_mime("audio/x-wav") == AudioFormat::Wav);
    CHECK(audio_format_from_mime("AUDIO/MP3") == AudioFormat::Mp3);
    CHECK(audio_format_from_mime("audio/ogg; codecs=opus") == AudioFormat::Ogg);
    CHECK(audio_format_from_mime("audio/x-flac") == AudioFormat::Flac);
    CHECK_FALSE(audio_format_from_mime("video/webm").has_value());

    CHECK(audio_format_from_path("memo.M4A") == AudioFormat::M4a);
    CHECK(audio_format_from_path("voice.opus") == AudioFormat::Ogg);
    CHECK(audio_format_from_path("take.aif") == AudioFormat::Aiff);
    // A .webm is read as a video.
    CHECK_FALSE(audio_format_from_path("clip.webm").has_value());

    CHECK(canonical_audio_mime("audio/mp3") == "audio/mpeg");
    CHECK(audio_mime_for_path("song.flac") == "audio/flac");
    CHECK(audio_format_name(AudioFormat::M4a) == "m4a");
}

TEST_CASE("Audio refusals say why in the model's words", "[audio]") {
    // codex-rs utils/audio wording for the Responses budget.
    CHECK(audio_request_limit_note(64ULL * 1024 * 1024)
          == "audio content omitted because the recordings in this conversation exceed the 64 MiB "
             "audio limit of one request; start a new conversation with fewer or shorter clips");
    CHECK(unsupported_audio_format_note({.formats = {AudioFormat::Wav, AudioFormat::Mp3}})
          == "audio content omitted because its format is not supported; use wav or mp3");
    CHECK(unsupported_audio_format_note(
              {.formats = {AudioFormat::Flac, AudioFormat::Wav, AudioFormat::Ogg}})
          == "audio content omitted because its format is not supported; use wav, ogg, or flac");
    CHECK(unsupported_audio_format_note({})
          == "<audio content omitted because you do not support audio input>");
}

TEST_CASE("A policy refuses formats, oversized recordings and past the request budget",
          "[audio]") {
    Recordings files;
    constexpr std::uintmax_t kMiB = 1024 * 1024;
    const AudioInputPolicy policy{
        .formats = {AudioFormat::Wav},
        .max_part_bytes = 2 * kMiB,
        .max_request_bytes = 3 * kMiB,
    };
    ChatRequest req = listen_to("m", {ContentPart::make_audio(files.sparse("old.wav", 2 * kMiB))});
    req.messages.push_back(Message{.role = "user", .content_parts = {
        ContentPart::make_audio(files.sparse("new.wav", 2 * kMiB)),
        ContentPart::make_audio(files.sparse("big.wav", 2 * kMiB + 1)),
        ContentPart::make_audio(files.sparse("song.mp3", 10)),
        ContentPart::make_audio(files.root.string() + "/gone.wav"),
    }});

    const auto refusals = plan_audio_refusals(req.messages, policy);
    const auto& newest = req.messages[1].content_parts;
    CHECK_FALSE(refusals.contains(&newest[0]));
    CHECK(refusals.at(&newest[1]) == kAudioTooLargePlaceholder);
    CHECK_THAT(refusals.at(&newest[2]), ContainsSubstring("use wav"));
    // Nothing to send: the serializer says the file is unavailable.
    CHECK_FALSE(refusals.contains(&newest[3]));
    // The newest recording kept the budget.
    CHECK_THAT(refusals.at(&req.messages[0].content_parts[0]), ContainsSubstring("exceed the 3 MiB audio limit"));
}

TEST_CASE("A full audio budget makes room for several recordings at once",
          "[audio][prompt-cache][regression]") {
    Recordings files;
    constexpr std::uintmax_t kMiB = 1024 * 1024;
    const AudioInputPolicy policy{
        .formats = {AudioFormat::Wav}, .max_part_bytes = kMiB, .max_request_bytes = 4 * kMiB};
    const auto clip = ContentPart::make_audio(files.sparse("clip.wav", kMiB));
    ChatRequest req;
    std::vector<std::size_t> refused;
    for (int turn = 0; turn < 8; ++turn) {
        req.messages.push_back(Message{.role = "user", .content_parts = {clip}});
        refused.push_back(plan_audio_refusals(req.messages, policy).size());
        req.messages.push_back(Message{.role = "assistant", .content = "Heard."});
    }
    // The fifth and eighth clips each empty the budget to half; the turns
    // between them leave what was sent unchanged.
    CHECK(refused == std::vector<std::size_t>{0, 0, 0, 0, 3, 3, 3, 6});
}

TEST_CASE("Wire formats state the audio they carry", "[audio]") {
    CHECK(OpenAIProtocol{}.audio_input().formats.contains(AudioFormat::Mp3));
    CHECK_FALSE(OpenAIProtocol{}.audio_input().formats.contains(AudioFormat::Flac));
    CHECK(MimoProtocol{}.audio_input().formats.contains(AudioFormat::Flac));
    // The gateway answers HTTP 400 for AAC and AIFF (live, 2026-12-18).
    CHECK_FALSE(MimoProtocol{}.audio_input().formats.contains(AudioFormat::Aac));
    CHECK(GeminiProtocol{}.audio_input().formats.contains(AudioFormat::Aiff));
    CHECK_FALSE(MistralProtocol{}.audio_input().carries_audio());
    CHECK_FALSE(DashScopeProtocol{}.audio_input().carries_audio());
    CHECK(GeminiAntigravityProtocol{}.audio_input().formats.contains(AudioFormat::Flac));
}

TEST_CASE("Antigravity sends recordings to Gemini models only", "[audio][gemini]") {
    Recordings files;
    const auto song = files.write("song.flac", kBytes);
    // Heard live through the hub, 2026-12-18 (gemini-2.5-flash, FLAC).
    const auto gemini = GeminiAntigravityProtocol{}.serialize(
        listen_to("gemini-2.5-flash", {ContentPart::make_audio(song)}));
    CHECK_THAT(gemini, ContainsSubstring(R"("mimeType":"audio/flac")"));

    const auto claude = GeminiAntigravityProtocol{}.serialize(
        listen_to("claude-sonnet-5-5-high", {ContentPart::make_audio(song)}));
    CHECK_THAT(claude, !ContainsSubstring("audio/flac"));
    CHECK_THAT(claude, ContainsSubstring("you do not support audio input"));
}

TEST_CASE("Chat Completions sends a recording as OpenAI's input_audio", "[audio]") {
    Recordings files;
    const auto memo = files.write("memo.wav", kBytes);
    const auto song = files.write("song.flac", kBytes);

    const auto payload = OpenAIProtocol{}.serialize(listen_to("gpt-audio", {
        ContentPart::make_text("Transcribe"),
        ContentPart::make_audio(memo),
        ContentPart::make_audio(song),
    }));
    CHECK_THAT(payload, ContainsSubstring(std::format(
        R"({{"type":"input_audio","input_audio":{{"data":"{}","format":"wav"}}}})", kBase64)));
    CHECK_THAT(payload, ContainsSubstring("use wav or mp3"));
    CHECK_THAT(payload, !ContainsSubstring("song.flac\",\"format"));
}

TEST_CASE("MiMo sends a recording as a data URL, in the formats it takes", "[audio][mimo]") {
    Recordings files;
    const auto song = files.write("song.flac", kBytes);
    const auto jingle = files.write("jingle.aac", kBytes);

    const auto payload = MimoProtocol{}.serialize(listen_to("mimo-v2.6-flash", {
        ContentPart::make_audio(song),
        ContentPart::make_audio(jingle),
    }));
    CHECK_THAT(payload, ContainsSubstring(std::format(
        R"({{"type":"input_audio","input_audio":{{"data":"data:audio/flac;base64,{}"}}}})", kBase64)));
    CHECK_THAT(payload, ContainsSubstring("use wav, mp3, m4a, ogg, or flac"));
    CHECK_THAT(payload, !ContainsSubstring("audio/aac"));
}

TEST_CASE("A wire without audio sends each recording as a note", "[audio]") {
    Recordings files;
    const auto memo = files.write("memo.wav", kBytes);
    const auto payload = MistralProtocol{}.serialize(
        listen_to("voxtral-small-latest", {ContentPart::make_audio(memo)}));
    CHECK_THAT(payload, !ContainsSubstring("input_audio"));
    CHECK_THAT(payload, ContainsSubstring("you do not support audio input"));
}

TEST_CASE("Gemini sends a recording as inline data under its audio guide's type",
          "[audio][gemini]") {
    Recordings files;
    const auto memo = files.write("memo.mp3", kBytes);
    const auto big = files.sparse("long.wav", 16ULL * 1000 * 1000);

    const auto payload = GeminiProtocol{}.serialize(listen_to("gemini-2.5-flash", {
        ContentPart::make_audio(memo),
        ContentPart::make_audio(big),
    }));
    CHECK_THAT(payload, ContainsSubstring(std::format(
        R"({{"inlineData":{{"mimeType":"audio/mp3","data":"{}"}}}})", kBase64)));
    CHECK_THAT(payload, ContainsSubstring(std::string(kAudioTooLargePlaceholder)));
}

TEST_CASE("Models that hear audio say so", "[audio]") {
    auto& registry = ModelRegistry::instance();
    for (const auto* model : {"mimo-v2.6-pro", "mimo-v2.6-flash", "mimo-v2.6-pro-ultraspeed",
                              "gemini-2.5-flash", "gemini-3.1-pro-preview"}) {
        CAPTURE(model);
        const auto info = registry.lookup(model);
        REQUIRE(info != nullptr);
        CHECK(info->supports(ModelCapability::AudioInput));
    }
}

TEST_CASE("Recordings a model cannot hear become notes where they stood", "[audio]") {
    ChatRequest req;
    req.messages.push_back(Message{.role = "user", .content = "Transcribe this",
                                   .content_parts = {ContentPart::make_audio("/tmp/memo.wav")}});
    req.messages.push_back(Message{.role = "tool", .content = "{\"kind\":\"audio\"}",
                                   .tool_call_id = "a",
                                   .content_parts = {ContentPart::make_audio("/tmp/call.wav")}});
    req.messages.push_back(Message{.role = "user", .content_parts = {
        ContentPart::make_text("And this?"), ContentPart::make_audio("/tmp/new.wav"),
        ContentPart::make_image("/tmp/shot.png", "image/png")}});

    omit_audio_inputs(req);
    CHECK_FALSE(request_has_audio_input(req));

    const std::string note = "<audio content omitted because you do not support audio input>";
    // The user's words stay beside the note.
    REQUIRE(req.messages[0].content_parts.size() == 2);
    CHECK(req.messages[0].content_parts[0].text == "Transcribe this");
    CHECK(req.messages[0].content_parts[1].text == note);
    // A tool result keeps its text and gains the note.
    CHECK(req.messages[1].content_parts.empty());
    CHECK_THAT(req.messages[1].content, ContainsSubstring(note));
    // The latest message keeps everything else in place.
    REQUIRE(req.messages[2].content_parts.size() == 3);
    CHECK(req.messages[2].content_parts[1].text == note);
    CHECK(req.messages[2].content_parts[2].type == ContentPartType::Image);
}
