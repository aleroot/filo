#include "ForkJson.hpp"

#include "../utils/JsonWriter.hpp"

#include <cstdint>
#include <string_view>
#include <utility>

namespace core::fork {

namespace {

void write_delivery(core::utils::JsonWriter& w, const Delivery& delivery) {
    auto _ = w.object();
    w.kv_str("outcome", to_string(delivery.outcome))
        .comma().kv_str("summary", delivery.summary)
        .comma().kv_str("artifacts", delivery.artifacts)
        .comma().kv_str("verification", delivery.verification)
        .comma().kv_str("delivered_at", delivery.delivered_at)
        .comma().kv_num("revision", delivery.revision);
}

void write_origin(core::utils::JsonWriter& w, const Origin& origin) {
    auto _ = w.object();
    w.kv_str("parent_id", origin.parent_id)
        .comma().kv_str("title", origin.title)
        .comma().kv_str("group", origin.group)
        .comma().kv_str("cache_key", origin.cache_key)
        .comma().kv_str("replaced_checkout", origin.replaced_checkout);
    if (origin.delivery) {
        w.comma().key("delivery");
        write_delivery(w, *origin.delivery);
    }
}

void write_child(core::utils::JsonWriter& w, const Child& child) {
    auto _ = w.object();
    w.kv_str("session_id", child.session_id)
        .comma().kv_str("title", child.title)
        .comma().kv_str("group", child.group)
        .comma().kv_str("working_dir", child.working_dir)
        .comma().kv_str("branch", child.branch)
        .comma().kv_str("created_at", child.created_at)
        .comma().kv_bool("announced", child.announced)
        .comma().kv_num("announced_revision", child.announced_revision)
        .comma().kv_str("start_tree", child.start_tree)
        .comma().kv_str("checkout", child.checkout)
        .comma().kv_bool("landed", child.landed);
    if (!child.key.empty()) w.comma().kv_str("key", child.key);
    if (!child.task.empty()) w.comma().kv_str("task", child.task);
}

void write_group(core::utils::JsonWriter& w, const Group& group) {
    auto _ = w.object();
    w.kv_str("name", group.name)
        .comma().kv_str("then", group.then)
        .comma().kv_bool("joined", group.joined);
}

[[nodiscard]] std::string text(simdjson::dom::object object, std::string_view key) {
    std::string_view value;
    return object[key].get(value) == simdjson::SUCCESS ? std::string(value) : std::string{};
}

[[nodiscard]] bool flag(simdjson::dom::object object, std::string_view key) {
    bool value = false;
    return object[key].get(value) == simdjson::SUCCESS && value;
}

[[nodiscard]] std::uint64_t count(simdjson::dom::object object, std::string_view key) {
    std::uint64_t value = 0;
    return object[key].get(value) == simdjson::SUCCESS ? value : 0;
}

[[nodiscard]] Delivery read_delivery(simdjson::dom::object object) {
    return Delivery{
        .outcome = parse_outcome(text(object, "outcome")).value_or(Outcome::blocked),
        .summary = text(object, "summary"),
        .artifacts = text(object, "artifacts"),
        .verification = text(object, "verification"),
        .delivered_at = text(object, "delivered_at"),
        .revision = count(object, "revision"),
    };
}

} // namespace

void append_lineage_json(std::string& out, const Lineage& lineage) {
    core::utils::JsonWriter w(512);
    {
        auto _ = w.object();
        bool first = true;
        const auto field = [&](std::string_view name) {
            if (!std::exchange(first, false)) w.comma();
            w.key(name);
        };
        if (lineage.origin) {
            field("origin");
            write_origin(w, *lineage.origin);
        }
        if (!lineage.children.empty()) {
            field("children");
            auto _children = w.array();
            for (std::size_t i = 0; i < lineage.children.size(); ++i) {
                if (i > 0) w.comma();
                write_child(w, lineage.children[i]);
            }
        }
        if (!lineage.groups.empty()) {
            field("groups");
            auto _groups = w.array();
            for (std::size_t i = 0; i < lineage.groups.size(); ++i) {
                if (i > 0) w.comma();
                write_group(w, lineage.groups[i]);
            }
        }
    }
    out += std::move(w).take();
}

Lineage parse_lineage_json(simdjson::dom::object object) {
    Lineage lineage;

    simdjson::dom::object origin_object;
    if (object["origin"].get(origin_object) == simdjson::SUCCESS) {
        Origin origin{
            .parent_id = text(origin_object, "parent_id"),
            .title = text(origin_object, "title"),
            .group = text(origin_object, "group"),
            .cache_key = text(origin_object, "cache_key"),
            .replaced_checkout = text(origin_object, "replaced_checkout"),
        };
        simdjson::dom::object delivery_object;
        if (origin_object["delivery"].get(delivery_object) == simdjson::SUCCESS) {
            origin.delivery = read_delivery(delivery_object);
        }
        if (!origin.parent_id.empty()) lineage.origin = std::move(origin);
    }

    simdjson::dom::array children;
    if (object["children"].get(children) == simdjson::SUCCESS) {
        for (simdjson::dom::element element : children) {
            simdjson::dom::object child_object;
            if (element.get(child_object) != simdjson::SUCCESS) continue;
            Child child{
                .session_id = text(child_object, "session_id"),
                .title = text(child_object, "title"),
                .group = text(child_object, "group"),
                .working_dir = text(child_object, "working_dir"),
                .branch = text(child_object, "branch"),
                .created_at = text(child_object, "created_at"),
                .announced = flag(child_object, "announced"),
                .announced_revision = count(child_object, "announced_revision"),
                .start_tree = text(child_object, "start_tree"),
                .checkout = text(child_object, "checkout"),
                .landed = flag(child_object, "landed"),
                .key = text(child_object, "key"),
                .task = text(child_object, "task"),
            };
            if (!child.session_id.empty()) lineage.children.push_back(std::move(child));
        }
    }

    simdjson::dom::array groups;
    if (object["groups"].get(groups) == simdjson::SUCCESS) {
        for (simdjson::dom::element element : groups) {
            simdjson::dom::object group_object;
            if (element.get(group_object) != simdjson::SUCCESS) continue;
            Group group{
                .name = text(group_object, "name"),
                .then = text(group_object, "then"),
                .joined = flag(group_object, "joined"),
            };
            if (!group.name.empty()) lineage.groups.push_back(std::move(group));
        }
    }
    return lineage;
}

} // namespace core::fork
