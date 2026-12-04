#include "ConnectionReuse.hpp"

#include <cpr/session.h>
#include <curl/curl.h>

#include <algorithm>
#include <array>
#include <cstdint>
#include <cctype>
#include <fcntl.h>
#include <mutex>
#include <unordered_map>
#include <utility>
#include <vector>

namespace core::llm::transport {

struct ConnectionLease::Lane {
    Lane() : share(curl_share_init()) {
        if (!share) return;
        const auto ok = curl_share_setopt(share, CURLSHOPT_LOCKFUNC, &Lane::lock) == CURLSHE_OK
            && curl_share_setopt(share, CURLSHOPT_UNLOCKFUNC, &Lane::unlock) == CURLSHE_OK
            && curl_share_setopt(share, CURLSHOPT_USERDATA, this) == CURLSHE_OK
            && curl_share_setopt(share, CURLSHOPT_SHARE, CURL_LOCK_DATA_CONNECT) == CURLSHE_OK
            && curl_share_setopt(share, CURLSHOPT_SHARE, CURL_LOCK_DATA_DNS) == CURLSHE_OK
            && curl_share_setopt(share, CURLSHOPT_SHARE, CURL_LOCK_DATA_SSL_SESSION) == CURLSHE_OK;
        if (!ok) {
            curl_share_cleanup(share);
            share = nullptr;
        }
    }
    ~Lane() {
        if (share) curl_share_cleanup(share);
    }
    Lane(const Lane&) = delete;
    Lane& operator=(const Lane&) = delete;

    // One lock per kind of shared data: libcurl may hold one while taking another.
    static void lock(CURL*, curl_lock_data data, curl_lock_access, void* lane) {
        static_cast<Lane*>(lane)->locks[static_cast<std::size_t>(data)].lock();
    }
    static void unlock(CURL*, curl_lock_data data, void* lane) {
        static_cast<Lane*>(lane)->locks[static_cast<std::size_t>(data)].unlock();
    }

    std::array<std::mutex, CURL_LOCK_DATA_LAST> locks;
    CURLSH* share = nullptr;
};

namespace {

constexpr std::size_t kIdleLanesPerOrigin = 4;
constexpr std::size_t kMaxOrigins = 32;

struct IdleLanes {
    struct Origin {
        std::vector<std::unique_ptr<ConnectionLease::Lane>> lanes;
        std::uint64_t returned = 0;
    };
    std::mutex mutex;
    std::unordered_map<std::string, Origin> by_origin;
    std::uint64_t returns = 0;
};

// Never destroyed: a lane's cleanup must not run after libcurl's global
// cleanup at exit, and the process closes the sockets anyway.
IdleLanes& idle_lanes() {
    static auto* lanes = new IdleLanes;
    return *lanes;
}

int close_on_exec(void*, curl_socket_t socket, curlsocktype) {
    const int flags = ::fcntl(socket, F_GETFD);
    if (flags >= 0) ::fcntl(socket, F_SETFD, flags | FD_CLOEXEC);
    return CURL_SOCKOPT_OK;
}

} // namespace

std::string connection_origin(std::string_view url) {
    const auto scheme_end = url.find("://");
    if (scheme_end == std::string_view::npos) return {};
    const auto authority_end = url.find_first_of("/?#", scheme_end + 3);
    std::string origin(url.substr(0, authority_end));
    std::ranges::transform(origin, origin.begin(),
                           [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
    return origin;
}

ConnectionLease::ConnectionLease(std::string_view url, std::string_view partition)
    : key_(connection_origin(url)) {
    if (key_.empty()) return;
    if (!partition.empty()) {
        key_ += '|';
        key_ += partition;
    }
    {
        auto& idle = idle_lanes();
        std::lock_guard lock(idle.mutex);
        if (const auto it = idle.by_origin.find(key_); it != idle.by_origin.end()) {
            lane_ = std::move(it->second.lanes.back());
            it->second.lanes.pop_back();
            if (it->second.lanes.empty()) idle.by_origin.erase(it);
        }
    }
    if (!lane_) lane_ = std::make_unique<Lane>();
}

ConnectionLease::~ConnectionLease() {
    if (!lane_ || !lane_->share) return;
    // Lanes that are dropped close their connections after the lock is released.
    std::vector<std::unique_ptr<Lane>> evicted;
    auto& idle = idle_lanes();
    std::lock_guard lock(idle.mutex);
    auto it = idle.by_origin.find(key_);
    if (it == idle.by_origin.end()) {
        if (idle.by_origin.size() >= kMaxOrigins) {
            // The origin returned to longest ago makes room for this one.
            const auto oldest = std::ranges::min_element(
                idle.by_origin, {}, [](const auto& entry) { return entry.second.returned; });
            evicted = std::move(oldest->second.lanes);
            idle.by_origin.erase(oldest);
        }
        it = idle.by_origin.try_emplace(key_).first;
    }
    it->second.returned = ++idle.returns;
    if (it->second.lanes.size() < kIdleLanesPerOrigin) it->second.lanes.push_back(std::move(lane_));
}

void ConnectionLease::attach(cpr::Session& session) const {
    const auto holder = session.GetCurlHolder();
    if (!holder || !holder->handle) return;
    curl_easy_setopt(holder->handle, CURLOPT_SOCKOPTFUNCTION, &close_on_exec);
    if (lane_ && lane_->share) curl_easy_setopt(holder->handle, CURLOPT_SHARE, lane_->share);
}

} // namespace core::llm::transport
