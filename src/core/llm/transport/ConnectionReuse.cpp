#include "ConnectionReuse.hpp"
#include "TcpKeepAlive.hpp"

#include <cpr/session.h>
#include <curl/curl.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <cstdint>
#include <cctype>
#include <fcntl.h>
#include <iterator>
#include <mutex>
#include <unordered_map>
#include <utility>
#include <vector>

namespace core::llm::transport {

struct ConnectionLease::Lane {
    // One lock per kind of shared data: libcurl may hold one while taking another.
    struct Locks {
        std::array<std::mutex, CURL_LOCK_DATA_LAST> kinds;
    };

    Lane() : share(curl_share_init()) {
        if (!share) return;
        const auto ok = curl_share_setopt(share, CURLSHOPT_LOCKFUNC, &Lane::lock) == CURLSHE_OK
            && curl_share_setopt(share, CURLSHOPT_UNLOCKFUNC, &Lane::unlock) == CURLSHE_OK
            && curl_share_setopt(share, CURLSHOPT_USERDATA, locks.get()) == CURLSHE_OK
            && curl_share_setopt(share, CURLSHOPT_SHARE, CURL_LOCK_DATA_CONNECT) == CURLSHE_OK
            && curl_share_setopt(share, CURLSHOPT_SHARE, CURL_LOCK_DATA_DNS) == CURLSHE_OK
            && curl_share_setopt(share, CURLSHOPT_SHARE, CURL_LOCK_DATA_SSL_SESSION) == CURLSHE_OK;
        if (!ok) {
            curl_share_cleanup(share);
            share = nullptr;
        }
    }
    ~Lane() {
        if (share && curl_share_cleanup(share) != CURLSHE_OK) {
            // A handle still uses the share, and libcurl will lock it when
            // that handle is cleaned up. Freeing the mutexes under it aborts
            // the process; keeping the share and its locks leaks a little.
            static_cast<void>(locks.release());
        }
    }
    Lane(const Lane&) = delete;
    Lane& operator=(const Lane&) = delete;

    static void lock(CURL*, curl_lock_data data, curl_lock_access, void* locks) {
        static_cast<Locks*>(locks)->kinds[static_cast<std::size_t>(data)].lock();
    }
    static void unlock(CURL*, curl_lock_data data, void* locks) {
        static_cast<Locks*>(locks)->kinds[static_cast<std::size_t>(data)].unlock();
    }

    // Declared before the share, which is set up to use them.
    std::unique_ptr<Locks> locks = std::make_unique<Locks>();
    CURLSH* share = nullptr;
    // When the lane was last returned: none of its connections has carried a
    // transfer since.
    std::chrono::steady_clock::time_point idle_since{};
};

namespace {

constexpr std::size_t kIdleLanesPerOrigin = 4;
constexpr std::size_t kMaxOrigins = 32;

using LaneList = std::vector<std::unique_ptr<ConnectionLease::Lane>>;

struct IdleLanes {
    struct Origin {
        LaneList lanes;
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

std::atomic<std::chrono::steady_clock::rep> idle_clock_offset{0};

std::chrono::steady_clock::time_point idle_now() {
    return std::chrono::steady_clock::now()
        + std::chrono::steady_clock::duration(idle_clock_offset.load(std::memory_order_relaxed));
}

// Moves every lane idle for kMaxIdleLaneAge or longer, of any origin, into
// @p evicted. A request takes the lane returned last, so after a burst of
// parallel requests the others would otherwise sit unused, holding sockets
// their servers have long closed. The caller destroys @p evicted after
// releasing the lock, since closing connections can block.
void evict_stale(IdleLanes& idle, std::chrono::steady_clock::time_point now, LaneList& evicted) {
    for (auto it = idle.by_origin.begin(); it != idle.by_origin.end();) {
        auto& lanes = it->second.lanes;
        // Returns append under this lock, so only a prefix can be stale.
        // Leave fresh lanes in place without allocating partition scratch space.
        const auto fresh = std::find_if(lanes.begin(), lanes.end(), [&](const auto& lane) {
            return now - lane->idle_since < kMaxIdleLaneAge;
        });
        std::move(lanes.begin(), fresh, std::back_inserter(evicted));
        lanes.erase(lanes.begin(), fresh);
        it = lanes.empty() ? idle.by_origin.erase(it) : std::next(it);
    }
}

std::string lane_key(std::string_view url, std::string_view partition) {
    std::string key = connection_origin(url);
    if (!key.empty() && !partition.empty()) {
        key += '|';
        key += partition;
    }
    return key;
}

int close_on_exec(void*, curl_socket_t socket, curlsocktype) {
    const int flags = ::fcntl(socket, F_GETFD);
    if (flags >= 0 && !(flags & FD_CLOEXEC)) ::fcntl(socket, F_SETFD, flags | FD_CLOEXEC);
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
    : key_(lane_key(url, partition)) {
    if (key_.empty()) return;
    // Declared before the lock, so stale lanes close after it is released.
    LaneList evicted;
    {
        auto& idle = idle_lanes();
        std::lock_guard lock(idle.mutex);
        // The lane returned last is taken even when it is stale: its
        // connections are past reuse, but its TLS sessions and DNS answers
        // still shorten the new connection's setup.
        if (const auto it = idle.by_origin.find(key_); it != idle.by_origin.end()) {
            lane_ = std::move(it->second.lanes.back());
            it->second.lanes.pop_back();
            if (it->second.lanes.empty()) idle.by_origin.erase(it);
        }
        evict_stale(idle, idle_now(), evicted);
    }
    if (!lane_) lane_ = std::make_unique<Lane>();
}

ConnectionLease::~ConnectionLease() {
    if (!lane_ || !lane_->share) return;
    // A handle still alive, kept by a cpr::Response, leaves the lane now:
    // its cleanup would otherwise lock the mutexes of a lane that may be
    // closed by then, which throws from ~CurlHolder and aborts.
    for (const auto& attached : attached_) {
        if (const auto holder = attached.lock(); holder && holder->handle) {
            curl_easy_setopt(holder->handle, CURLOPT_SHARE, nullptr);
        }
    }
    // Lanes that are dropped close their connections after the lock is released.
    LaneList evicted;
    auto& idle = idle_lanes();
    std::lock_guard lock(idle.mutex);
    const auto now = idle_now();
    evict_stale(idle, now, evicted);
    auto it = idle.by_origin.find(key_);
    if (it == idle.by_origin.end()) {
        if (idle.by_origin.size() >= kMaxOrigins) {
            // The origin returned to longest ago makes room for this one.
            const auto oldest = std::ranges::min_element(
                idle.by_origin, {}, [](const auto& entry) { return entry.second.returned; });
            std::ranges::move(oldest->second.lanes, std::back_inserter(evicted));
            idle.by_origin.erase(oldest);
        }
        it = idle.by_origin.try_emplace(key_).first;
    }
    it->second.returned = ++idle.returns;
    if (it->second.lanes.size() < kIdleLanesPerOrigin) {
        lane_->idle_since = now;
        it->second.lanes.push_back(std::move(lane_));
    }
}

void ConnectionLease::attach(cpr::Session& session) {
    const auto holder = session.GetCurlHolder();
    if (!holder || !holder->handle) return;
    enable_tcp_keepalive(holder->handle);
    curl_easy_setopt(holder->handle, CURLOPT_SOCKOPTFUNCTION, &close_on_exec);
    if (lane_ && lane_->share) {
        curl_easy_setopt(holder->handle, CURLOPT_SHARE, lane_->share);
        attached_.push_back(holder);
    }
}

namespace detail {

void attach_untracked(const ConnectionLease& lease, cpr::Session& session) {
    const auto holder = session.GetCurlHolder();
    if (holder && holder->handle && lease.lane_ && lease.lane_->share) {
        curl_easy_setopt(holder->handle, CURLOPT_SHARE, lease.lane_->share);
    }
}

std::size_t idle_lane_count(std::string_view url, std::string_view partition) {
    auto& idle = idle_lanes();
    std::lock_guard lock(idle.mutex);
    const auto it = idle.by_origin.find(lane_key(url, partition));
    return it == idle.by_origin.end() ? 0 : it->second.lanes.size();
}

void set_idle_clock_offset(std::chrono::steady_clock::duration offset) {
    idle_clock_offset.store(offset.count(), std::memory_order_relaxed);
}

} // namespace detail

} // namespace core::llm::transport
