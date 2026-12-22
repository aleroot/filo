#pragma once

/**
 * @file Synchronized.hpp
 * @brief A value that can only be reached under the mutex guarding it.
 *
 * The lock and the data it guards are one object, so no code can read the
 * value without the lock, or forget which mutex guards it. A Synchronized
 * is meant as a leaf lock: the function given to with_lock must not call
 * code that may take another lock, so no lock order can be inverted.
 */

#include <concepts>
#include <functional>
#include <mutex>
#include <type_traits>
#include <utility>

namespace core::utils {

template <typename T, typename Mutex = std::mutex>
class Synchronized {
public:
    Synchronized() = default;

    template <typename... Args>
        requires std::constructible_from<T, Args...>
    explicit Synchronized(std::in_place_t, Args&&... args) : value_(std::forward<Args>(args)...) {}

    Synchronized(const Synchronized&) = delete;
    Synchronized& operator=(const Synchronized&) = delete;

    /// Runs @p f on the value, under the lock, and returns what it returns.
    template <std::invocable<T&> F>
    decltype(auto) with_lock(F&& f) {
        std::lock_guard lock(mutex_);
        return std::invoke(std::forward<F>(f), value_);
    }

    template <std::invocable<const T&> F>
    decltype(auto) with_lock(F&& f) const {
        std::lock_guard lock(mutex_);
        return std::invoke(std::forward<F>(f), value_);
    }

    /// A copy of the value, taken under the lock.
    [[nodiscard]] T copy() const
        requires std::copy_constructible<T>
    {
        std::lock_guard lock(mutex_);
        return value_;
    }

private:
    mutable Mutex mutex_;
    T value_{};
};

} // namespace core::utils
