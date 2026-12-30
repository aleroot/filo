#pragma once

#include "JsonText.hpp"

#include <limits>
#include <simdjson.h>

namespace core::utils::json {

/// What an ondemand parser can iterate for @p text without copying it: the
/// string itself when its spare capacity already holds SIMDJSON_PADDING bytes
/// (simdjson's own std::string view does the same), else a padded copy kept
/// in @p storage. Request lines can be megabytes.
[[nodiscard]] inline simdjson::padded_string_view padded_view(const std::string& text,
                                                              simdjson::padded_string& storage) {
    if (text.capacity() - text.size() >= simdjson::SIMDJSON_PADDING) {
        return simdjson::padded_string_view(text.data(), text.size(), text.capacity());
    }
    storage = simdjson::padded_string(text);
    return storage;
}

// ---------------------------------------------------------------------------
// ignore_error — deliberately discard an optional simdjson lookup.
//
// simdjson marks simdjson_result::get() with warn_unused_result. GCC, unlike
// clang, does not accept `(void)` / static_cast<void> as an acknowledgement of
// that attribute, so every "absent key keeps the fallback" site has to feed the
// error code to a real call instead. Use this whenever the lookup failing is a
// valid outcome; check the code explicitly when it is not.
// ---------------------------------------------------------------------------
inline void ignore_error(simdjson::error_code) noexcept {}

// ---------------------------------------------------------------------------
// ParserRetentionGuard — bound what a reused simdjson parser keeps resident.
//
// A simdjson parser sizes its buffers to the largest document it has parsed
// (about 13x the input for dom, 5x for ondemand) and never shrinks them. A
// thread_local parser therefore pins its high-water mark for the life of the
// thread: one 5 MB tool result left 75 MB resident in a long-running server.
//
// Declare the guard immediately after the parser. When the scope ends, a
// parser that grew past kMaxRetainedCapacity is replaced by a fresh one, which
// releases its buffers. Documents under the limit keep reusing the warm
// buffers, so the common path allocates nothing. Only valid when nothing the
// scope returns still refers into the parser's memory.
// ---------------------------------------------------------------------------
template <typename Parser>
class ParserRetentionGuard {
public:
    /// Input bytes whose buffers may stay resident between parses.
    static constexpr std::size_t kMaxRetainedCapacity = 64 * 1024;

    explicit ParserRetentionGuard(Parser& parser) noexcept : parser_(parser) {}
    ParserRetentionGuard(const ParserRetentionGuard&) = delete;
    ParserRetentionGuard& operator=(const ParserRetentionGuard&) = delete;

    ~ParserRetentionGuard() {
        if (parser_.capacity() > kMaxRetainedCapacity) parser_ = Parser{};
    }

private:
    Parser& parser_;
};

[[nodiscard]] inline bool bool_field(simdjson::dom::object object,
                                     std::string_view key,
                                     bool fallback = false) {
    bool value = fallback;
    ignore_error(object[key].get(value));
    return value;
}

[[nodiscard]] inline std::string string_field(simdjson::dom::object object,
                                              std::string_view key,
                                              std::string_view fallback = {}) {
    std::string_view value;
    if (object[key].get(value) == simdjson::SUCCESS) {
        return std::string(value);
    }
    return std::string(fallback);
}

[[nodiscard]] inline std::optional<std::string>
optional_string_field(const simdjson::dom::object& object,
                      std::string_view key) {
    std::string_view value;
    if (object[key].get(value) == simdjson::SUCCESS) {
        return std::string(value);
    }
    return std::nullopt;
}

[[nodiscard]] inline std::optional<std::string>
first_string_field(const simdjson::dom::object& object,
                   std::initializer_list<std::string_view> keys) {
    for (const auto key : keys) {
        if (auto value = optional_string_field(object, key); value.has_value()) {
            return value;
        }
    }
    return std::nullopt;
}

[[nodiscard]] inline std::optional<std::string>
first_string_field(const simdjson::dom::object& object) {
    for (const auto field : object) {
        std::string_view value;
        if (field.value.get(value) == simdjson::SUCCESS) {
            return std::string(value);
        }
    }
    return std::nullopt;
}

[[nodiscard]] inline std::string first_string_field_or_empty(
    const simdjson::dom::object& object,
    std::initializer_list<std::string_view> keys) {
    return first_string_field(object, keys).value_or(std::string{});
}

[[nodiscard]] inline int64_t int64_field(simdjson::dom::object object,
                                         std::string_view key,
                                         int64_t fallback = 0) {
    int64_t value = fallback;
    ignore_error(object[key].get(value));
    return value;
}

[[nodiscard]] inline int int_field(simdjson::dom::object object,
                                   std::string_view key,
                                   int fallback = 0) {
    return static_cast<int>(int64_field(object, key, fallback));
}

[[nodiscard]] inline std::optional<int>
optional_int_field_clamped(const simdjson::dom::object& object, std::string_view key) {
    int64_t signed_value = 0;
    if (object[key].get(signed_value) == simdjson::SUCCESS) {
        if (signed_value > std::numeric_limits<int>::max()) {
            return std::numeric_limits<int>::max();
        }
        if (signed_value < std::numeric_limits<int>::min()) {
            return std::numeric_limits<int>::min();
        }
        return static_cast<int>(signed_value);
    }

    uint64_t unsigned_value = 0;
    if (object[key].get(unsigned_value) == simdjson::SUCCESS) {
        if (unsigned_value > static_cast<uint64_t>(std::numeric_limits<int>::max())) {
            return std::numeric_limits<int>::max();
        }
        return static_cast<int>(unsigned_value);
    }

    return std::nullopt;
}

[[nodiscard]] inline std::optional<int64_t>
first_int64_field(const simdjson::dom::object& object,
                  std::initializer_list<std::string_view> keys) {
    for (const auto key : keys) {
        int64_t value = 0;
        if (object[key].get(value) == simdjson::SUCCESS) {
            return value;
        }
    }
    return std::nullopt;
}


namespace schema {

/// The `type` ensure_property_types gives a schema object that names none:
/// from its enum/const values, then its structural keywords, else "string".
[[nodiscard]] std::string_view inferred_type_name(simdjson::dom::object schema);

/// True when the schema object combines others (anyOf/oneOf/allOf/not/
/// if-then-else/$ref), so its type comes from them rather than inference.
[[nodiscard]] bool has_schema_combinator(simdjson::dom::object schema);

} // namespace schema
} // namespace core::utils::json
