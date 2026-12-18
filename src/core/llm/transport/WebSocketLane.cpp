#include "WebSocketLane.hpp"

#include "CurlWebSocketTransport.hpp"

namespace core::llm::transport {

WebSocketLane::WebSocketLane()
    : client_(std::make_unique<CurlWebSocketTransport>()) {}

WebSocketLane::~WebSocketLane() = default;

bool WebSocketLane::available() const noexcept {
    return enabled_.load(std::memory_order_relaxed);
}

void WebSocketLane::disable() noexcept {
    enabled_.store(false, std::memory_order_relaxed);
}

void WebSocketLane::reset() {
    client_->reset();
    enabled_.store(true, std::memory_order_relaxed);
}

} // namespace core::llm::transport
