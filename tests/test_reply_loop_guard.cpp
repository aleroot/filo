#include <catch2/catch_test_macros.hpp>
#include <catch2/matchers/catch_matchers_string.hpp>

#include "core/llm/ReplyLoopGuard.hpp"

#include <algorithm>
#include <cstdint>
#include <optional>
#include <string>

using core::llm::ReplyLoopGuard;
using core::llm::ReplyLoopTrip;
using core::llm::StreamChunk;
using Catch::Matchers::ContainsSubstring;

namespace {

std::string repeat(std::string_view piece, std::size_t times) {
    std::string out;
    for (std::size_t i = 0; i < times; ++i) out += piece;
    return out;
}

/// Feeds @p text as reasoning, @p step bytes at a time.
std::optional<ReplyLoopTrip> reason(ReplyLoopGuard& guard, std::string_view text, std::size_t step = 7) {
    for (std::size_t at = 0; at < text.size(); at += step) {
        if (auto trip = guard.feed(StreamChunk::make_reasoning(std::string(text.substr(at, step))))) return trip;
    }
    return std::nullopt;
}

std::optional<ReplyLoopTrip> say(ReplyLoopGuard& guard, std::string_view text, std::size_t step = 7) {
    for (std::size_t at = 0; at < text.size(); at += step) {
        if (auto trip = guard.feed(StreamChunk::make_content(std::string(text.substr(at, step))))) return trip;
    }
    return std::nullopt;
}

} // namespace

TEST_CASE("A reasoning loop of a few sentences trips once the window is full", "[loop-guard]") {
    const std::string round = "Now.\nWriting.\nGo. Let me write.\nOK.\n";  // five units
    ReplyLoopGuard guard;
    // 255 units: one short of the window.
    CHECK_FALSE(reason(guard, repeat(round, 51)).has_value());
    const auto trip = reason(guard, round);
    REQUIRE(trip.has_value());
    CHECK(trip->reasoning);
    CHECK(trip->shape == core::llm::ReplyLoopShape::Window);
    CHECK(trip->window == core::llm::kLoopWindow);
    CHECK(trip->units.size() == 5);
    CHECK(trip->units.front() == "Now.");
    const auto message = core::llm::reply_loop_message(*trip);
    CHECK_THAT(message, ContainsSubstring("the model's reasoning was stuck in a loop"));
    CHECK_THAT(message, ContainsSubstring(R"("Now." "Writing.")"));
    CHECK_THAT(message, ContainsSubstring("Ask again."));
}

TEST_CASE("Varied output never trips the loop guard", "[loop-guard]") {
    ReplyLoopGuard guard;
    SECTION("code and logs differ line to line") {
        std::string code;
        for (int i = 0; i < 2000; ++i) code += "    value_" + std::to_string(i) + " = compute(" + std::to_string(i * 7) + ");\n";
        CHECK_FALSE(say(guard, code).has_value());
    }
    SECTION("seventeen sentences in rotation are one too many") {
        // Answer text: in reasoning the paragraph reading would see one
        // paragraph restated (see the restated-paragraph case).
        std::string rotation;
        for (char c = 'a'; c < 'a' + 17; ++c) rotation += std::string("Step ") + std::string(3, c) + ".\n";
        CHECK_FALSE(say(guard, repeat(rotation, 60)).has_value());
    }
    SECTION("rules, braces and numbers are not sentences") {
        CHECK_FALSE(say(guard, repeat("}\n------\n0x00ff 0x00ff\n", 400)).has_value());
    }
    SECTION("a long base64 line has one long word") {
        std::string blob;
        for (int i = 0; i < 20000; ++i) blob += "QWxhZGRpbjpvcGVuIHNlc2FtZQ"[i % 26];
        CHECK_FALSE(say(guard, blob).has_value());
    }
    SECTION("Morse code is marks that never repeat exactly") {
        std::string morse;
        const char* letters[] = {".-", "-...", "-.-.", "-..", ".", "..-.", "--.", "....", "..", ".---"};
        std::uint32_t state = 1;
        for (int i = 0; i < 6000; ++i) {
            state = state * 1103515245u + 12345u;
            morse += std::string(letters[(state >> 16) % 10]) + " ";
        }
        CHECK_FALSE(say(guard, morse).has_value());
    }
}

TEST_CASE("A loop with no break trips as a run-on", "[loop-guard]") {
    SECTION("the same word over and over") {
        ReplyLoopGuard guard;
        const auto trip = say(guard, repeat("mcp ", 4000));
        REQUIRE(trip.has_value());
        CHECK_FALSE(trip->reasoning);
        CHECK(trip->shape == core::llm::ReplyLoopShape::RunOn);
        CHECK(trip->units == std::vector<std::string>{"mcp mcp mcp"});
        CHECK(trip->window == 3 * core::llm::kLoopUnitMost);
        CHECK_THAT(core::llm::reply_loop_message(*trip), ContainsSubstring("without a break"));
    }
    SECTION("an emoji") {
        ReplyLoopGuard guard;
        const auto trip = say(guard, repeat("🤯", 13000), 5);  // splits code points across chunks
        REQUIRE(trip.has_value());
        CHECK(trip->shape == core::llm::ReplyLoopShape::RunOn);
        CHECK(trip->units == std::vector<std::string>{"🤯🤯🤯"});
    }
    SECTION("a few words that rotate") {
        ReplyLoopGuard guard;
        // In no fixed order, so it is not one piece repeated.
        const char* words[] = {"now ", "writing ", "go ", "ok ", "let ", "me "};
        std::string text;
        std::uint32_t state = 7;
        while (text.size() < 16000) {
            state = state * 1103515245u + 12345u;
            text += words[(state >> 16) % 6];
        }
        // As answer text: in reasoning the paragraph reading calls it a stall first.
        const auto trip = say(guard, text);
        REQUIRE(trip.has_value());
        CHECK_FALSE(trip->reasoning);
        CHECK(trip->shape == core::llm::ReplyLoopShape::RunOn);
        // A cut at the unit limit can split one word in two.
        CHECK(trip->units.size() >= 6);
        CHECK(trip->units.size() <= 8);
        CHECK(std::ranges::find(trip->units, std::string{"writing"}) != trip->units.end());
    }
}

TEST_CASE("The loop guard reads CJK sentences split mid-character", "[loop-guard]") {
    ReplyLoopGuard guard;
    // "。" ends a sentence on its own; every chunk boundary splits a code point.
    const auto trip = say(guard, repeat("好的。现在写。", 200), 4);
    REQUIRE(trip.has_value());
    CHECK(trip->units == std::vector<std::string>{"好的。", "现在写。"});
}

TEST_CASE("Reasoning and text are separate channels and reset clears both", "[loop-guard]") {
    ReplyLoopGuard guard;
    const std::string round = "Again.\n";
    CHECK_FALSE(reason(guard, repeat(round, 200)).has_value());
    CHECK_FALSE(say(guard, repeat(round, 200)).has_value());
    guard.reset();
    CHECK_FALSE(reason(guard, repeat(round, 200)).has_value());
    const auto trip = reason(guard, repeat(round, 56));
    REQUIRE(trip.has_value());
    CHECK(trip->units == std::vector<std::string>{"Again."});
}

TEST_CASE("Run-on detection matches the reference cases", "[loop-guard]") {
    using core::llm::run_on_words;
    CHECK(run_on_words(U">>>>>>>>>>>>") == std::vector<std::string>{">>>"});
    CHECK_FALSE(run_on_words(U"     ").has_value());
    CHECK_FALSE(run_on_words(U"12121212").has_value());
    CHECK_FALSE(run_on_words(U"The quick brown fox jumps over the lazy dog while nine more words follow").has_value());
    CHECK(run_on_words(U"Go Go go GO go go go go") == std::vector<std::string>{"go"});
}

TEST_CASE("A window loop starts at the oldest unit of the window", "[loop-guard]") {
    // Twenty different sentences, then a loop of five: the window holds at
    // most sixteen different units once only eleven of the twenty are left in it.
    std::string prefix;
    std::vector<std::size_t> starts;
    for (int i = 0; i < 20; ++i) {
        starts.push_back(prefix.size());
        prefix += "Fact number " + std::to_string(i) + " about item" + std::string(1, static_cast<char>('a' + i)) + ".\n";
    }
    const std::string round = "Now.\nWriting.\nGo. Let me write.\nOK.\n";
    ReplyLoopGuard guard;
    REQUIRE_FALSE(reason(guard, prefix).has_value());
    const auto trip = reason(guard, repeat(round, 60));
    REQUIRE(trip.has_value());
    CHECK(trip->shape == core::llm::ReplyLoopShape::Window);
    CHECK(trip->loop_start == starts[9]);
}

namespace {

/// Six paragraphs of real progress, each naming a different file and symbol.
std::string progress_paragraphs() {
    const char* topics[] = {"parser", "lexer", "scheduler", "renderer", "allocator", "watcher"};
    std::string text;
    for (int i = 0; i < 6; ++i) {
        const std::string topic = topics[i];
        text += "Reading src/core/" + topic + "/" + topic + "_impl.cpp shows that " + topic
            + "_state_" + std::to_string(i) + " is updated twice per call, once in setup" + std::to_string(i)
            + " and once in the " + topic + " teardown path, which explains the duplicate entries.\n\n";
    }
    return text;
}

} // namespace

TEST_CASE("Reasoning that restates one paragraph with drifting wording trips", "[loop-guard]") {
    const std::string progress = progress_paragraphs();
    const char* endings[] = {"early.", "prematurely.", "too soon.", "before startup.", "ahead of time."};
    std::string loop;
    for (const char* ending : endings) {
        loop += "I need to make sure the configuration is loaded before the server starts, so I will verify "
                "that the loader runs first and that nothing else reads the settings ";
        loop += ending;
        loop += "\n\n";
    }
    ReplyLoopGuard guard;
    const auto trip = reason(guard, progress + loop);
    REQUIRE(trip.has_value());
    CHECK(trip->reasoning);
    CHECK(trip->shape == core::llm::ReplyLoopShape::Restated);
    CHECK(trip->window == 4);
    // The loop starts at its first paragraph: everything before it is kept.
    CHECK(trip->loop_start == progress.size());
    CHECK_THAT(core::llm::reply_loop_message(*trip), ContainsSubstring("restating one paragraph 4 times"));
}

TEST_CASE("Reasoning that reshuffles the same filler without naming anything trips", "[loop-guard]") {
    const char* filler[] = {"just", "keep", "going", "pushing", "ahead", "steadily", "maintaining",
                            "momentum", "doing", "it", "now", "carefully", "moving", "forward", "again"};
    std::string first_paragraph;
    std::string text;
    std::uint32_t state = 11;
    for (int p = 0; p < 12; ++p) {
        // The first paragraph uses every word once; the rest reshuffle them.
        std::string paragraph;
        for (int w = 0; w < 18; ++w) {
            state = state * 1103515245u + 12345u;
            const auto word = p == 0 ? w % 15 : (state >> 16) % 15;
            paragraph += std::string(filler[word]) + (w == 17 ? ".\n\n" : " ");
        }
        if (p == 0) first_paragraph = paragraph;
        text += paragraph;
    }
    ReplyLoopGuard guard;
    const auto trip = reason(guard, text);
    REQUIRE(trip.has_value());
    CHECK(trip->shape == core::llm::ReplyLoopShape::Stalled);
    CHECK(trip->window == 8);
    // The first paragraph brought new words; the stall begins after it.
    CHECK(trip->loop_start == first_paragraph.size());
}

TEST_CASE("Reasoning paragraphs that make progress never trip", "[loop-guard]") {
    SECTION("every paragraph names a new file and symbol") {
        std::string text;
        for (int i = 0; i < 40; ++i) {
            text += "Next I looked at src/module" + std::to_string(i) + "/handler.cpp, where handleRequest"
                + std::to_string(i) + " forwards the payload to queue_" + std::to_string(i)
                + " and returns before the acknowledgement is written, so the caller retries.\n\n";
        }
        ReplyLoopGuard guard;
        CHECK_FALSE(reason(guard, text).has_value());
    }
    SECTION("a table's rows differ only in data") {
        std::string text = "Comparing the measurements:\n\n";
        for (int i = 0; i < 30; ++i) {
            text += "| run | case | time | result |\n|---|---|---|---|\n| " + std::to_string(i)
                + " | the same benchmark case again | " + std::to_string(i * 3) + " ms | passed as expected |\n\n";
        }
        ReplyLoopGuard guard;
        CHECK_FALSE(reason(guard, text).has_value());
    }
    SECTION("restated answer text is left to the unit window") {
        ReplyLoopGuard guard;
        std::string loop;
        for (int i = 0; i < 12; ++i) {
            loop += "I need to make sure the configuration is loaded before the server starts, so I will "
                    "verify that the loader runs first and that nothing reads the settings early.\n\n";
        }
        CHECK_FALSE(say(guard, loop).has_value());
    }
}
