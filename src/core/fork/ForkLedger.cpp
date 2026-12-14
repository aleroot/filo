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
                                                   const DeliveryLookup& deliveries,
                                                   std::string_view key) const {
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
    if (!key.empty()) {
        const auto taken = std::ranges::find_if(lineage_.children, [&](const Child& child) {
            return child.key == key && !deliveries(child.session_id).has_value();
        });
        if (taken != lineage_.children.end()) {
            return std::unexpected(std::format("Fork {} already works on {}.", taken->session_id, key));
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

std::expected<std::vector<Member>, std::string> ForkLedger::to_land(
    std::string_view self,
    std::string_view group,
    const std::vector<std::string>& forks,
    const DeliveryLookup& deliveries) const {
    const auto member_of = [&](std::string_view id) -> std::optional<Member> {
        const auto it = std::ranges::find(lineage_.children, id, &Child::session_id);
        if (it == lineage_.children.end()) return std::nullopt;
        return Member{.child = *it, .delivery = deliveries(it->session_id)};
    };

    std::vector<Member> chosen;
    if (!self.empty()) {
        auto member = member_of(self);
        if (!member) return std::unexpected("The thread that started this fork no longer lists it.");
        chosen.push_back(std::move(*member));
    } else if (!group.empty()) {
        if (this->group(group) == nullptr) {
            return std::unexpected(std::format("This conversation has no group '{}'.", group));
        }
        chosen = members(group, deliveries);
        std::erase_if(chosen, [](const Member& member) { return member.child.landed; });
        if (chosen.empty()) {
            return std::unexpected(std::format("Every fork of group '{}' has landed.", group));
        }
    } else if (!forks.empty()) {
        for (const auto& id : forks) {
            auto member = member_of(id);
            if (!member) {
                return std::unexpected(std::format("'{}' is not a fork of this conversation.", id));
            }
            const bool listed = std::ranges::any_of(chosen, [&](const Member& known) {
                return known.child.session_id == id;
            });
            if (!listed) chosen.push_back(std::move(*member));
        }
    } else {
        for (auto& member : members({}, deliveries)) {
            if (!member.child.branch.empty() && !member.child.landed && member.delivery) {
                chosen.push_back(std::move(member));
            }
        }
        if (chosen.empty()) {
            return std::unexpected(
                "No delivered fork of this conversation has work in a worktree to land.");
        }
    }

    for (const auto& member : chosen) {
        const auto& child = member.child;
        if (child.landed) {
            return std::unexpected(std::format("\"{}\" ({}) has already landed.", child.title,
                                               child.session_id));
        }
        if (child.branch.empty()) {
            return std::unexpected(std::format(
                "\"{}\" ({}) works in this checkout, so its changes are already there.",
                child.title, child.session_id));
        }
        if (self.empty() && !member.delivery) {
            return std::unexpected(std::format(
                "\"{}\" ({}) has not delivered, so its work may be unfinished. Land it once it "
                "delivers, or ask it to land its own work.",
                child.title, child.session_id));
        }
    }
    return chosen;
}

void ForkLedger::mark_landed(std::string_view session_id) {
    if (auto* child = find_child(session_id)) child->landed = true;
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
