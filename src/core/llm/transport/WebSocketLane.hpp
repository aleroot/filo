#pragma once

#include <atomic>
#include <memory>

namespace core::llm::transport {

class CurlWebSocketTransport;

/**
 * A provider's WebSocket transport, and whether its requests may still use
 * it. A lane that failed is disabled, so requests go over HTTPS, until the
 * conversation resets.
 */
class WebSocketLane {
public:
    WebSocketLane();
    ~WebSocketLane();

    WebSocketLane(const WebSocketLane&) = delete("owns one connection");
    WebSocketLane& operator=(const WebSocketLane&) = delete("owns one connection");

    [[nodiscard]] bool available() const noexcept;
    void disable() noexcept;
    /// Drops the connection and enables the lane again.
    void reset();

    [[nodiscard]] CurlWebSocketTransport& client() const noexcept { return *client_; }

private:
    std::unique_ptr<CurlWebSocketTransport> client_;
    std::atomic_bool enabled_{true};
};

} // namespace core::llm::transport
