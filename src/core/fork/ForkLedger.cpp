#include "ForkLedger.hpp"

#include <algorithm>
#include <format>
#include <utility>

namespace core::fork {

namespace {

[[nodiscard]] bool is_news(const Child& child, const Delivery& delivery) noexcept {
    return !child.announced || child.announced_revision != delivery.revision;
}

} // namespace

bool Announcement::all_done() const noexcept {
    return std::ranges::all_of(members, [](const Member& member) {
        return member.delivery.has_value() && member.delivery->outcome == Outcome::done;
    });
}

std::expected<void, std::string> ForkLedger::admit(std::string_view group,
                                                   std::string_view then,
                                                   const DeliveryLookup& deliveries) const {
    if (lineage_.origin.has_value()) {
        return std::unexpected(
            "A fork cannot start forks of its own. Deliver what you have and let the "
            "thread that started you decide.");
    }
    if (const auto* existing = this->group(group)) {
        if (existing->joined) {
            return std::unexpected(std::format(
                "Group '{}' has already joined. Name a new group for new work.", group));
        }
        if (!then.empty() && !existing->then.empty() && existing->then != then) {
            return std::unexpected(std::format(
                "Group '{}' already has a different follow-up. Omit `then`, or repeat it "
                "exactly.",
                group));
        }
    }
    const auto working = std::ranges::count_if(lineage_.children, [&](const Child& child) {
        return !deliveries(child.session_id).has_value();
    });
    if (static_cast<std::size_t>(working) >= kMaxWorkingForks) {
        return std::unexpected(std::format(
            "{} forks are already working, the most one thread may run at once. Wait for "
            "one to deliver.",
            working));
    }
    return {};
}

void ForkLedger::record(Child child, std::string then) {
    if (auto* existing = find_group(child.group)) {
        if (existing->then.empty()) existing->then = std::move(then);
    } else {
        lineage_.groups.push_back(Group{.name = child.group, .then = std::move(then)});
    }
    lineage_.children.push_back(std::move(child));
}

std::vector<Member> ForkLedger::members(std::string_view group,
                                        const DeliveryLookup& deliveries) const {
    std::vector<Member> found;
    for (const auto& child : lineage_.children) {
        if (group.empty() || child.group == group) {
            found.push_back(Member{.child = child, .delivery = deliveries(child.session_id)});
        }
    }
    return found;
}

std::vector<Announcement> ForkLedger::due(const DeliveryLookup& deliveries) const {
    std::vector<Announcement> news;
    for (const auto& group : lineage_.groups) {
        auto members = this->members(group.name, deliveries);
        if (members.empty()) continue;
        if (!group.joined) {
            const bool everyone_delivered = std::ranges::all_of(
                members, [](const Member& member) { return member.delivery.has_value(); });
            if (everyone_delivered) {
                news.push_back(Announcement{
                    .kind = Announcement::Kind::join,
                    .group = group.name,
                    .then = group.then,
                    .members = std::move(members),
                });
            }
            continue;
        }
        for (auto& member : members) {
            if (member.delivery && is_news(member.child, *member.delivery)) {
                news.push_back(Announcement{
                    .kind = Announcement::Kind::update,
                    .group = group.name,
                    .members = {std::move(member)},
                });
            }
        }
    }
    return news;
}

void ForkLedger::settle(const Announcement& announcement) {
    if (announcement.kind == Announcement::Kind::join) {
        if (auto* group = find_group(announcement.group)) group->joined = true;
    }
    for (const auto& member : announcement.members) {
        auto* child = find_child(member.child.session_id);
        if (child == nullptr || !member.delivery) continue;
        child->announced = true;
        child->announced_revision = member.delivery->revision;
    }
}

const Group* ForkLedger::group(std::string_view name) const noexcept {
    const auto it = std::ranges::find(lineage_.groups, name, &Group::name);
    return it == lineage_.groups.end() ? nullptr : &*it;
}

Group* ForkLedger::find_group(std::string_view name) noexcept {
    const auto it = std::ranges::find(lineage_.groups, name, &Group::name);
    return it == lineage_.groups.end() ? nullptr : &*it;
}

Child* ForkLedger::find_child(std::string_view session_id) noexcept {
    const auto it = std::ranges::find(lineage_.children, session_id, &Child::session_id);
    return it == lineage_.children.end() ? nullptr : &*it;
}

} // namespace core::fork
