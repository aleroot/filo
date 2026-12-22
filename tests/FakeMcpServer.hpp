#pragma once

#include "core/config/ConfigManager.hpp"
#include "core/utils/JsonValue.hpp"

#include <httplib.h>

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <format>
#include <mutex>
#include <string>
#include <thread>

namespace test_support {

/// A Streamable HTTP MCP server with one tool whose initialize answer is held
/// back for up to `delay`, or until release().
class FakeMcpServer {
public:
    FakeMcpServer(std::string tool, std::chrono::milliseconds delay)
        : tool_(std::move(tool)), delay_(delay) {
        server_.Post("/mcp", [this](const httplib::Request& request, httplib::Response& response) {
            handle(request, response);
        });
        server_.Delete("/mcp", [this](const httplib::Request&, httplib::Response& response) {
            ++deletes_;
            response.status = 200;
        });
        port_ = server_.bind_to_any_port("127.0.0.1");
        listener_ = std::jthread([this] { server_.listen_after_bind(); });
        server_.wait_until_ready();
    }

    ~FakeMcpServer() {
        release();
        server_.stop();
    }

    void release() {
        {
            std::lock_guard lock(mutex_);
            released_ = true;
        }
        gate_.notify_all();
    }

    /// Hold the next initialize answers back again, until release().
    void hold() {
        std::lock_guard lock(mutex_);
        released_ = false;
    }

    /// Offer @p tool instead from the next tools/list on.
    void set_tool(std::string tool) {
        std::lock_guard lock(mutex_);
        tool_ = std::move(tool);
    }

    [[nodiscard]] std::string url() const { return std::format("http://127.0.0.1:{}/mcp", port_); }
    [[nodiscard]] int deletes() const { return deletes_.load(); }

private:
    void handle(const httplib::Request& request, httplib::Response& response) {
        const auto body = core::utils::JsonValue::parse(request.body);
        const auto* id = body ? body->find("id") : nullptr;
        if (!id) {
            response.status = 202;
            return;
        }
        const auto* method_value = body->find("method");
        const std::string method(method_value ? method_value->as_string() : "");
        std::string result = "{}";
        if (method == "initialize") {
            {
                std::unique_lock lock(mutex_);
                gate_.wait_for(lock, delay_, [&] { return released_; });
            }
            result = R"({"protocolVersion":"2025-11-25","capabilities":{"tools":{}},)"
                     R"("serverInfo":{"name":"fake","version":"1"}})";
            response.set_header("Mcp-Session-Id", "fake-session");
        } else if (method == "tools/list") {
            std::lock_guard lock(mutex_);
            result = std::format(
                R"({{"tools":[{{"name":"{}","description":"d","inputSchema":{{"type":"object"}}}}]}})",
                tool_);
        }
        response.set_content(
            std::format(R"({{"jsonrpc":"2.0","id":{},"result":{}}})", id->dump(), result),
            "application/json");
    }

    std::string tool_;
    std::chrono::milliseconds delay_;
    std::mutex mutex_;
    std::condition_variable gate_;
    bool released_ = false;
    std::atomic<int> deletes_{0};
    httplib::Server server_;
    int port_ = 0;
    std::jthread listener_;  // declared last: joined after stop()
};

inline core::config::McpServerConfig http_server(std::string name, const FakeMcpServer& server) {
    core::config::McpServerConfig config;
    config.name = std::move(name);
    config.transport = "http";
    config.url = server.url();
    config.auth = "none";
    return config;
}

} // namespace test_support
