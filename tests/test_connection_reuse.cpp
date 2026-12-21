#include <catch2/catch_test_macros.hpp>
#include <cpr/cpr.h>
#include <httplib.h>

#include "core/llm/transport/ConnectionReuse.hpp"

#include <arpa/inet.h>
#include <netinet/in.h>
#include <sys/socket.h>
#include <sys/stat.h>

#include <charconv>
#include <filesystem>
#include <format>
#include <mutex>
#include <optional>
#include <set>
#include <string>
#include <thread>

using core::llm::transport::ConnectionLease;
using core::llm::transport::kMaxIdleLaneAge;
namespace detail = core::llm::transport::detail;

namespace {

/// Records the client port of every request it answers.
class PortRecordingServer {
public:
    PortRecordingServer() {
        server_.Post("/v1", [this](const httplib::Request& request, httplib::Response& response) {
            {
                std::lock_guard lock(mutex_);
                client_ports_.insert(request.remote_port);
            }
            response.set_content("{}", "application/json");
        });
        port_ = server_.bind_to_any_port("127.0.0.1");
        if (port_ > 0) thread_ = std::thread([this] { server_.listen_after_bind(); });
    }
    ~PortRecordingServer() {
        server_.stop();
        if (thread_.joinable()) thread_.join();
    }

    [[nodiscard]] bool running() const { return port_ > 0; }
    [[nodiscard]] std::string url() const { return std::format("http://127.0.0.1:{}/v1", port_); }

    /// How many distinct connections the server has answered on.
    [[nodiscard]] std::size_t connections_seen() {
        std::lock_guard lock(mutex_);
        return client_ports_.size();
    }

    /// This process's sockets on the client end of a connection the server
    /// answered on, whatever state the connection has reached.
    [[nodiscard]] std::size_t open_client_sockets() {
        std::set<int> ports;
        {
            std::lock_guard lock(mutex_);
            ports = client_ports_;
        }
        std::size_t count = 0;
#if defined(__APPLE__)
        const std::filesystem::path descriptors = "/dev/fd";
#else
        const std::filesystem::path descriptors = "/proc/self/fd";
#endif
        for (const auto& entry : std::filesystem::directory_iterator(descriptors)) {
            const auto name = entry.path().filename().string();
            int fd = -1;
            const auto [end, error] = std::from_chars(name.data(), name.data() + name.size(), fd);
            if (error != std::errc{} || end != name.data() + name.size()) continue;
            struct stat status {};
            if (::fstat(fd, &status) != 0 || !S_ISSOCK(status.st_mode)) continue;
            sockaddr_in local{};
            socklen_t length = sizeof(local);
            if (::getsockname(fd, reinterpret_cast<sockaddr*>(&local), &length) != 0
                || local.sin_family != AF_INET) {
                continue;
            }
            if (ports.contains(ntohs(local.sin_port))) ++count;
        }
        return count;
    }

private:
    httplib::Server server_;
    std::thread thread_;
    int port_ = 0;
    std::mutex mutex_;
    std::set<int> client_ports_;
};

/// Posts through @p lease; the session is gone, as the lease requires, on return.
long post_through(ConnectionLease& lease, const std::string& url) {
    cpr::Session session;
    lease.attach(session);
    session.SetUrl(cpr::Url{url});
    session.SetBody(cpr::Body{"{}"});
    session.SetTimeout(cpr::Timeout{5000});
    return session.Post().status_code;
}

/// Moves the idle-lane clock ahead for one scope.
struct IdleClockAhead {
    explicit IdleClockAhead(std::chrono::steady_clock::duration offset) {
        detail::set_idle_clock_offset(offset);
    }
    ~IdleClockAhead() { detail::set_idle_clock_offset({}); }
    IdleClockAhead(const IdleClockAhead&) = delete;
    IdleClockAhead& operator=(const IdleClockAhead&) = delete;
};

/// Opens two connections to @p url at once and returns both lanes idle.
void open_two_lanes(const std::string& url, std::string_view partition) {
    ConnectionLease first(url, partition);
    REQUIRE(post_through(first, url) == 200);
    // The first lane is still lent out, so this request opens a second one.
    ConnectionLease second(url, partition);
    REQUIRE(post_through(second, url) == 200);
}

} // namespace

TEST_CASE("Lanes left idle past libcurl's reuse age close their sockets",
          "[connection-reuse]") {
    PortRecordingServer server;
    REQUIRE(server.running());
    const auto url = server.url();
    constexpr std::string_view kPartition = "test-stale-same-origin";

    open_two_lanes(url, kPartition);
    REQUIRE(detail::idle_lane_count(url, kPartition) == 2);
    REQUIRE(server.open_client_sockets() == 2);

    const IdleClockAhead later(kMaxIdleLaneAge);
    {
        ConnectionLease next(url, kPartition);
        // The lane returned last is lent; the one under it is closed.
        CHECK(detail::idle_lane_count(url, kPartition) == 0);
        CHECK(server.open_client_sockets() == 1);
        CHECK(post_through(next, url) == 200);
    }
    CHECK(detail::idle_lane_count(url, kPartition) == 1);
    CHECK(server.open_client_sockets() == 1);
}

TEST_CASE("Any lease closes the stale lanes of every origin and keeps fresh ones",
          "[connection-reuse]") {
    PortRecordingServer server;
    REQUIRE(server.running());
    const auto url = server.url();
    constexpr std::string_view kPartition = "test-stale-other-origin";
    const std::string other = "http://other-origin.invalid/v1";

    open_two_lanes(url, kPartition);
    REQUIRE(server.open_client_sockets() == 2);

    {
        const IdleClockAhead almost(kMaxIdleLaneAge - std::chrono::seconds(1));
        ConnectionLease unrelated(other, kPartition);
    }
    CHECK(detail::idle_lane_count(url, kPartition) == 2);
    CHECK(server.open_client_sockets() == 2);

    {
        const IdleClockAhead later(kMaxIdleLaneAge);
        ConnectionLease unrelated(other, kPartition);
    }
    CHECK(detail::idle_lane_count(url, kPartition) == 0);
    CHECK(server.open_client_sockets() == 0);
}

TEST_CASE("A lane in use within its idle age keeps its connection for the next request",
          "[connection-reuse]") {
    PortRecordingServer server;
    REQUIRE(server.running());
    const auto url = server.url();
    constexpr std::string_view kPartition = "test-fresh-reuse";

    {
        ConnectionLease lease(url, kPartition);
        REQUIRE(post_through(lease, url) == 200);
    }
    const IdleClockAhead later(kMaxIdleLaneAge - std::chrono::seconds(1));
    {
        ConnectionLease lease(url, kPartition);
        REQUIRE(post_through(lease, url) == 200);
    }
    // Both requests went over the one connection.
    CHECK(server.connections_seen() == 1);
    CHECK(server.open_client_sockets() == 1);
    CHECK(detail::idle_lane_count(url, kPartition) == 1);
}

TEST_CASE("A response kept past its lease lets the lane close and frees its handle safely",
          "[connection-reuse][regression]") {
    PortRecordingServer server;
    REQUIRE(server.running());
    const auto url = server.url();
    constexpr std::string_view kPartition = "test-response-outlives-lease";

    // A cpr::Response shares the curl handle of the session that made it, as
    // HttpStreamExchange's attempt keeps one after its lease is returned.
    std::optional<cpr::Response> kept;
    {
        ConnectionLease lease(url, kPartition);
        cpr::Session session;
        lease.attach(session);
        session.SetUrl(cpr::Url{url});
        session.SetBody(cpr::Body{"{}"});
        session.SetTimeout(cpr::Timeout{5000});
        kept.emplace(session.Post());
        REQUIRE(kept->status_code == 200);
    }
    REQUIRE(detail::idle_lane_count(url, kPartition) == 1);

    {
        const IdleClockAhead later(kMaxIdleLaneAge);
        ConnectionLease unrelated("http://other-origin.invalid/v1", kPartition);
    }
    // The lane is closed although the response still holds its handle.
    CHECK(detail::idle_lane_count(url, kPartition) == 0);
    CHECK(server.open_client_sockets() == 0);
    // The handle's cleanup must not reach the closed lane (it used to lock
    // its freed mutexes and abort filo from ~CurlHolder).
    kept.reset();
}

TEST_CASE("A lane closed under a handle it never lent keeps its locks alive for that handle",
          "[connection-reuse][regression]") {
    PortRecordingServer server;
    REQUIRE(server.running());
    const auto url = server.url();
    constexpr std::string_view kPartition = "test-untracked-handle";

    std::optional<cpr::Response> kept;
    {
        ConnectionLease lease(url, kPartition);
        cpr::Session session;
        detail::attach_untracked(lease, session);
        session.SetUrl(cpr::Url{url});
        session.SetBody(cpr::Body{"{}"});
        session.SetTimeout(cpr::Timeout{5000});
        kept.emplace(session.Post());
        REQUIRE(kept->status_code == 200);
    }
    {
        const IdleClockAhead later(kMaxIdleLaneAge);
        ConnectionLease unrelated("http://other-origin.invalid/v1", kPartition);
    }
    REQUIRE(detail::idle_lane_count(url, kPartition) == 0);
    // libcurl refused to free the share the handle still uses; its cleanup
    // locks the share's mutexes, which must still exist.
    kept.reset();
}
