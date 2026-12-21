#pragma once

#include <chrono>
#include <cstddef>
#include <memory>
#include <string>
#include <string_view>
#include <vector>

namespace cpr {
struct CurlHolder;
class Session;
}

namespace core::llm::transport {

class ConnectionLease;

namespace detail {
/// Puts @p session on @p lease's lane without the lease knowing, as a caller
/// bypassing attach() would. For tests.
void attach_untracked(const ConnectionLease& lease, cpr::Session& session);
} // namespace detail

/// How long a returned lane may stay idle before it is closed: libcurl's
/// CURLOPT_MAXAGE_CONN default, past which it reuses none of its connections.
inline constexpr std::chrono::seconds kMaxIdleLaneAge{118};

/**
 * Lends one provider request the open connections of earlier requests.
 *
 * A fresh libcurl handle per request otherwise pays DNS, TCP and TLS again on
 * every call of an agent loop: about 140 ms to api.minimax.io warm and over
 * 500 ms cold, where a kept-alive connection pays nothing. Connections live in
 * a libcurl share ("lane") per origin. libcurl does not support one connection
 * cache in concurrent threads, so a lease holds its lane exclusively and
 * parallel requests take other lanes.
 *
 * On destruction the lease detaches every handle it lent the lane to and
 * returns the lane, with its idle connections, for the next request. A
 * cpr::Response keeps its session's handle alive, so a handle can outlive the
 * lease; detached, its cleanup never reaches a lane that was since closed or
 * lent on.
 * Lanes idle for kMaxIdleLaneAge are closed whenever a lease is taken or
 * returned, so the sockets of a past burst of parallel requests do not stay
 * open after their servers have hung up.
 */
class ConnectionLease {
public:
    /// @p partition keeps connections opened under different socket rules
    /// apart, so that a network-policy request never inherits a connection
    /// that its bound socket check did not admit.
    explicit ConnectionLease(std::string_view url, std::string_view partition = {});
    ~ConnectionLease();
    ConnectionLease(const ConnectionLease&) = delete;
    ConnectionLease& operator=(const ConnectionLease&) = delete;

    /// Lets @p session use and keep this lane's connections. Its sockets are
    /// close-on-exec, so an idle one is never inherited by a spawned command.
    void attach(cpr::Session& session);

    struct Lane;

private:
    friend void detail::attach_untracked(const ConnectionLease&, cpr::Session&);

    std::string key_;
    std::unique_ptr<Lane> lane_;
    std::vector<std::weak_ptr<cpr::CurlHolder>> attached_;
};

/// The lane key of @p url: its lower-case scheme, host and port.
[[nodiscard]] std::string connection_origin(std::string_view url);

namespace detail {
/// The idle lanes kept for @p url under @p partition. For tests.
[[nodiscard]] std::size_t idle_lane_count(std::string_view url, std::string_view partition = {});
/// Runs the idle-lane clock @p offset ahead of steady_clock. For tests.
void set_idle_clock_offset(std::chrono::steady_clock::duration offset);
} // namespace detail

} // namespace core::llm::transport
