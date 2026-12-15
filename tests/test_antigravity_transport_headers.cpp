#include <catch2/catch_test_macros.hpp>
#include <cpr/cpr.h>
#include <httplib.h>

#include "core/auth/GoogleAntigravityIdentity.hpp"

#include <format>
#include <mutex>
#include <optional>
#include <string>
#include <thread>

namespace {

/// `ok` compressed with gzip.
constexpr unsigned char kGzippedOk[] = {0x1f, 0x8b, 0x08, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x03,
                                        0xcb, 0xcf, 0x06, 0x00, 0x47, 0xdd, 0xdc, 0x79, 0x02, 0x00,
                                        0x00, 0x00};

/// Answers POST /echo with a gzip body and keeps the headers of the last request.
class HeaderRecordingServer {
public:
    HeaderRecordingServer() {
        server_.Post("/echo", [this](const httplib::Request& request, httplib::Response& response) {
            {
                std::lock_guard lock(mutex_);
                headers_ = request.headers;
            }
            response.set_content(std::string(reinterpret_cast<const char*>(kGzippedOk),
                                             sizeof kGzippedOk),
                                 "text/plain");
            response.set_header("Content-Encoding", "gzip");
        });
        port_ = server_.bind_to_any_port("127.0.0.1");
        if (port_ > 0) thread_ = std::thread([this] { server_.listen_after_bind(); });
    }
    ~HeaderRecordingServer() {
        server_.stop();
        if (thread_.joinable()) thread_.join();
    }

    [[nodiscard]] bool running() const { return port_ > 0; }
    [[nodiscard]] std::string url() const { return std::format("http://127.0.0.1:{}/echo", port_); }

    [[nodiscard]] std::optional<std::string> header(const std::string& name) {
        std::lock_guard lock(mutex_);
        const auto it = headers_.find(name);
        if (it == headers_.end()) return std::nullopt;
        return it->second;
    }

private:
    httplib::Server server_;
    std::thread thread_;
    int port_ = -1;
    std::mutex mutex_;
    httplib::Headers headers_;
};

} // namespace

TEST_CASE("The hub's transport headers reach the wire as its Go client sends them",
          "[antigravity][headers]") {
    HeaderRecordingServer server;
    REQUIRE(server.running());

    cpr::Session session;
    session.SetUrl(cpr::Url{server.url()});
    session.SetBody(cpr::Body{"{}"});

    // As cpr sends them: libcurl's own Accept, every coding it knows.
    session.SetHeader(cpr::Header{{"Content-Type", "application/json"}});
    auto response = session.Post();
    REQUIRE(response.status_code == 200);
    CHECK(server.header("Accept") == "*/*");
    CHECK(server.header("Accept-Encoding") != "gzip");

    // As the hub sends them, on every request of a reused session.
    session.SetHeader(core::auth::antigravity::control_plane_headers("Bearer token"));
    for (int request = 0; request < 2; ++request) {
        response = session.Post();
        REQUIRE(response.status_code == 200);
        CHECK(response.text == "ok");
        CHECK_FALSE(server.header("Accept").has_value());
        CHECK(server.header("Accept-Encoding") == "gzip");
        CHECK(server.header("Authorization") == "Bearer token");
        CHECK(server.header("User-Agent") == core::auth::antigravity::user_agent());
    }
}
