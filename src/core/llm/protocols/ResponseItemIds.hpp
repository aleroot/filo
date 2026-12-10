#pragma once

#include <string>
#include <string_view>
#include <vector>

namespace core::llm::protocols {

/// The prefix of a Responses item id for an item of @p type (`message` →
/// `msg`, `function_call_output` → `fco`), or empty for an item that carries
/// no id (a control item such as `configuration_update`).
/// codex-rs protocol/src/models.rs ResponseItem::id_prefix.
[[nodiscard]] std::string_view response_item_id_prefix(std::string_view type) noexcept;

/// Gives every serialized input item in @p items that has no `id` one:
/// `<prefix>_<uuid>`, the uuid derived from @p scope (the conversation), the
/// item, and how many identical items precede it. The same conversation
/// therefore gets the same ids on every request, and identical items get
/// different ones. Items the endpoint produced keep the ids it gave them.
/// codex-rs assigns ids the same way (thread-context-ids, uuid v5 by
/// content); these are RFC 9562 v8 uuids over SHA-256.
void assign_missing_item_ids(std::vector<std::string>& items, std::string_view scope);

/// @p item without the id assign_missing_item_ids gave it, so the copy sent
/// and the endpoint's echo of the same item compare equal.
[[nodiscard]] std::string without_assigned_id(std::string_view item);

} // namespace core::llm::protocols
