#pragma once

// ForkLedger — the parent's side of forking: which forks it started, which
// group each joins, and what it has already been told.
//
// Pure bookkeeping over a Lineage. Deliveries are never copied into the
// parent: each fork keeps its own (Origin::delivery) and a DeliveryLookup
// reads it, so a fork that delivers while its parent is not loaded is heard
// the next time the parent is, and nothing is written to another session.

#include "ForkTypes.hpp"

#include <cstddef>
#include <expected>
#include <functional>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

namespace core::fork {

/// A fork and its latest delivery; no delivery means it is still working.
struct Member {
    Child child;
    std::optional<Delivery> delivery = std::nullopt;
};

/// Something the parent has not heard yet.
struct Announcement {
    enum class Kind {
        /// Every fork of a group delivered.
        join,
        /// A fork of a group that already joined delivered again.
        update,
    };

    Kind kind = Kind::join;
    std::string group;
    /// The group's follow-up. Only a join carries one.
    std::string then = {};
    std::vector<Member> members = {};

    /// True when every member finished its assignment.
    [[nodiscard]] bool all_done() const noexcept;
};

/// A fork's latest delivery wherever it is kept; nullopt while it works.
using DeliveryLookup =
    std::function<std::optional<Delivery>(std::string_view session_id)>;

class ForkLedger {
public:
    /// Forks of one parent that may work at the same time.
    static constexpr std::size_t kMaxWorkingForks = 4;

    explicit ForkLedger(Lineage& lineage) noexcept : lineage_(lineage) {}

    /// Why a new fork may not join @p group with follow-up @p then. Checked
    /// before anything is created, so a refusal leaves nothing behind.
    [[nodiscard]] std::expected<void, std::string> admit(
        std::string_view group,
        std::string_view then,
        const DeliveryLookup& deliveries) const;

    /// Records a fork admit() accepted; a non-empty @p then becomes its
    /// group's follow-up.
    void record(Child child, std::string then);

    /// The forks of @p group, or every fork when it is empty, in start order.
    [[nodiscard]] std::vector<Member> members(std::string_view group,
                                              const DeliveryLookup& deliveries) const;

    /// What the parent should hear now, oldest group first. Changes nothing:
    /// a caller that cannot deliver an announcement yet asks again later.
    [[nodiscard]] std::vector<Announcement> due(const DeliveryLookup& deliveries) const;

    /// Marks @p announcement as heard.
    void settle(const Announcement& announcement);

    [[nodiscard]] const Group* group(std::string_view name) const noexcept;

private:
    [[nodiscard]] Group* find_group(std::string_view name) noexcept;
    [[nodiscard]] Child* find_child(std::string_view session_id) noexcept;

    Lineage& lineage_;
};

} // namespace core::fork
