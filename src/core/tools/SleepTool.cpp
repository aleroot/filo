#include "SleepTool.hpp"

#include "ToolNames.hpp"

#include <simdjson.h>

#include <algorithm>
#include <format>
#include <thread>

namespace core::tools {
namespace {

/// How often a wait checks whether it should end early.
constexpr std::chrono::milliseconds kWakePoll{50};

} // namespace

ToolDefinition sleep_definition() {
    return ToolDefinition{
        .name = std::string(names::kSleep),
        .title = std::string(names::kSleepTitle),
        .description =
            "Pause execution for a specified duration. The sleep ends early when new input "
            "arrives for the active turn. Returns the elapsed wall-clock time.",
        .input_schema = std::format(
            R"({{"type":"object","properties":{{"duration_ms":{{"type":"number",)"
            R"("description":"How long to sleep in milliseconds. Must be between 1 and {}."}}}},)"
            R"("required":["duration_ms"],"additionalProperties":false}})",
            kMaxSleep.count()),
        .annotations = {.read_only_hint = true, .idempotent_hint = true},
    };
}

std::expected<std::chrono::milliseconds, std::string> sleep_duration(std::string_view arguments) {
    simdjson::dom::parser parser;
    const simdjson::padded_string padded(arguments);
    simdjson::dom::object object;
    if (parser.parse(padded).get(object) != simdjson::SUCCESS) {
        return std::unexpected("arguments must be a JSON object");
    }
    double milliseconds = 0;
    if (object["duration_ms"].get(milliseconds) != simdjson::SUCCESS
        || milliseconds < 1 || milliseconds > static_cast<double>(kMaxSleep.count())) {
        return std::unexpected(std::format("duration_ms must be between 1 and {}", kMaxSleep.count()));
    }
    return std::chrono::milliseconds(static_cast<std::int64_t>(milliseconds));
}

SleepEnd sleep_until_woken(std::chrono::milliseconds duration,
                           const std::function<bool()>& should_wake) {
    const auto deadline = std::chrono::steady_clock::now() + duration;
    while (true) {
        if (should_wake && should_wake()) return SleepEnd::Interrupted;
        const auto now = std::chrono::steady_clock::now();
        if (now >= deadline) return SleepEnd::Completed;
        std::this_thread::sleep_for(std::min<std::chrono::steady_clock::duration>(deadline - now, kWakePoll));
    }
}

std::string sleep_result(std::chrono::duration<double> elapsed, SleepEnd end) {
    // codex-rs sleep.rs output.
    return std::format("Wall time: {:.4f} seconds\n{}", elapsed.count(),
                       end == SleepEnd::Interrupted ? "Sleep interrupted by new input."
                                                    : "Sleep completed.");
}

} // namespace core::tools
