#include "EventStreamFramer.hpp"

#include <utility>

namespace core::llm::transport {

EventStreamFramer::EventStreamFramer(std::string delimiter)
    : delimiter_(std::move(delimiter)) {}

void EventStreamFramer::append(std::string_view data) {
    buffer_.append(data);
}

std::optional<std::string_view> EventStreamFramer::next_event() {
    std::size_t pos = buffer_.find(delimiter_, start_);
    std::size_t delimiter_length = delimiter_.size();
    if (delimiter_ == "\n\n") {
        const std::size_t crlf_pos = buffer_.find("\r\n\r\n", start_);
        if (crlf_pos != std::string::npos && (pos == std::string::npos || crlf_pos < pos)) {
            pos = crlf_pos;
            delimiter_length = 4;
        }
    }
    if (pos == std::string::npos) return std::nullopt;

    const std::string_view event{buffer_.data() + start_, pos - start_};
    start_ = pos + delimiter_length;
    return event;
}

void EventStreamFramer::compact() {
    if (start_ == 0) return;
    if (start_ >= buffer_.size()) {
        clear();
        return;
    }
    if (start_ >= 8192 || start_ * 2 >= buffer_.size()) {
        buffer_.erase(0, start_);
        start_ = 0;
    }
}

std::string_view EventStreamFramer::remainder() const noexcept {
    return std::string_view(buffer_).substr(start_);
}

void EventStreamFramer::clear() noexcept {
    buffer_.clear();
    start_ = 0;
}

} // namespace core::llm::transport
