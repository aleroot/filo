#pragma once

#include <cstddef>
#include <optional>
#include <string>
#include <string_view>

namespace core::llm::transport {

/**
 * Splits a streamed response body into the events its delimiter separates.
 *
 * Bytes arrive in arbitrary pieces; an event is handed out once its delimiter
 * has arrived. Most SSE providers end an event with "\n\n", some with CRLF
 * framing, so an "\n\n" delimiter also accepts "\r\n\r\n".
 */
class EventStreamFramer {
public:
    explicit EventStreamFramer(std::string delimiter);

    void append(std::string_view data);

    /// The next complete event. The view lives until the next append(),
    /// compact() or clear().
    [[nodiscard]] std::optional<std::string_view> next_event();

    /// Releases the events already handed out. Erases in large steps rather
    /// than once per event, which would make a long stream quadratic.
    void compact();

    /// What arrived after the last complete event.
    [[nodiscard]] std::string_view remainder() const noexcept;

    void clear() noexcept;

private:
    std::string delimiter_;
    std::string buffer_;
    std::size_t start_ = 0;
};

} // namespace core::llm::transport
