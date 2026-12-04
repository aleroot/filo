#pragma once

#include <memory>
#include <string>
#include <string_view>

namespace cpr {
class Session;
}

namespace core::llm::transport {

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
 * The session it is attached to must be destroyed before the lease, which
 * then returns the lane, with its idle connections, for the next request.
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
    void attach(cpr::Session& session) const;

    struct Lane;

private:
    std::string key_;
    std::unique_ptr<Lane> lane_;
};

/// The lane key of @p url: its lower-case scheme, host and port.
[[nodiscard]] std::string connection_origin(std::string_view url);

} // namespace core::llm::transport
