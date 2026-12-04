#pragma once

#include <chrono>
#include <cstdint>
#include <optional>

namespace core::llm::routing {

/// One finished response, as the router timed it.
struct ResponseTiming {
    /// Request start to the first streamed output (text, reasoning or tool call).
    std::chrono::milliseconds first_output{0};
    /// Request start to the final chunk.
    std::chrono::milliseconds total{0};
    /// Output tokens the provider reported; 0 when it reported none.
    std::int32_t output_tokens = 0;
};

/// How fast a route answers, measured so that a long reply does not count as a
/// slow provider. The wall time of one response mostly measures how much was
/// written: recorded agent requests range from ~50 output tokens (p10) to
/// ~1000 (p90). So the wait before the first output and the generation rate
/// are tracked apart, and a route is judged by the time it would take to
/// write the same, typical reply.
class ResponseSpeed {
public:
    /// The reply size every route is compared on: the median output of
    /// recorded agent requests (~240 tokens).
    static constexpr double kTypicalOutputTokens = 256.0;

    void observe(const ResponseTiming& timing);

    /// Milliseconds this route would take for a typical reply; empty until a
    /// response reported its output tokens and streamed them over time.
    [[nodiscard]] std::optional<double> predicted_ms() const;

private:
    struct Ema {
        double value = 0.0;
        bool seeded = false;
        void add(double sample);
    };

    Ema first_output_ms_;
    // The rate is the ratio of the two averages, not an average of per-reply
    // rates: a 40-token tool call streamed in one burst would otherwise weigh
    // as much as a 2000-token answer.
    Ema generation_ms_;
    Ema generated_tokens_;
};

} // namespace core::llm::routing
