#include <catch2/catch_test_macros.hpp>

#include "core/llm/ResponseInterrupts.hpp"
#include "core/llm/transport/EventStreamFramer.hpp"

#include <string>
#include <vector>

using core::llm::ResponseInterrupts;
using core::llm::protocols::InterruptOutcome;
using core::llm::transport::EventStreamFramer;

namespace {

std::vector<std::string> drain(EventStreamFramer& framer) {
    std::vector<std::string> events;
    while (const auto event = framer.next_event()) events.emplace_back(*event);
    framer.compact();
    return events;
}

} // namespace

TEST_CASE("An event is handed out once its delimiter has arrived", "[llm][stream]") {
    EventStreamFramer framer("\n\n");
    framer.append("data: one\n");
    CHECK(drain(framer).empty());
    framer.append("\ndata: two\n\ndata: thr");
    CHECK(drain(framer) == std::vector<std::string>{"data: one", "data: two"});
    CHECK(framer.remainder() == "data: thr");
    framer.append("ee\n\n");
    CHECK(drain(framer) == std::vector<std::string>{"data: three"});
    CHECK(framer.remainder().empty());
}

TEST_CASE("An SSE stream may frame its events with CRLF", "[llm][stream]") {
    EventStreamFramer framer("\n\n");
    framer.append("data: a\r\n\r\ndata: b\n\n");
    CHECK(drain(framer) == std::vector<std::string>{"data: a", "data: b"});

    // Another delimiter is taken as it is.
    EventStreamFramer lines("\n");
    lines.append("{\"a\":1}\r\n\r\n{\"b\":2}\n");
    CHECK(drain(lines) == std::vector<std::string>{"{\"a\":1}\r", "\r", "{\"b\":2}"});
}

TEST_CASE("A long stream keeps only what it has not handed out", "[llm][stream]") {
    EventStreamFramer framer("\n\n");
    for (int i = 0; i < 2000; ++i) {
        framer.append("data: " + std::to_string(i) + "\n\n");
        REQUIRE(drain(framer) == std::vector<std::string>{"data: " + std::to_string(i)});
    }
    framer.append("data: tail");
    CHECK(drain(framer).empty());
    CHECK(framer.remainder() == "data: tail");
    framer.clear();
    CHECK(framer.remainder().empty());
}

TEST_CASE("The endpoint is asked once to stop the response it serves", "[llm][interrupt]") {
    ResponseInterrupts interrupts;
    CHECK_FALSE(interrupts.claim().has_value());

    interrupts.observe_response("");
    CHECK_FALSE(interrupts.claim().has_value());

    interrupts.observe_response("resp_1");
    CHECK(interrupts.claim() == "resp_1");
    CHECK_FALSE(interrupts.claim().has_value());

    // An answer about another response says nothing about this one.
    interrupts.observe_answer("resp_other", InterruptOutcome::Rejected);
    CHECK(interrupts.outcome() == InterruptOutcome::None);
    interrupts.observe_answer("resp_1", InterruptOutcome::Rejected);
    CHECK(interrupts.outcome() == InterruptOutcome::Rejected);

    // A new request does not name the previous one's response.
    interrupts.begin_request();
    CHECK(interrupts.outcome() == InterruptOutcome::None);
    CHECK_FALSE(interrupts.claim().has_value());
}
