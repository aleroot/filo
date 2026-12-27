#include "ToolSchema.hpp"

#include "ArgumentCoercion.hpp"
#include "ToolSchemaInternal.hpp"
#include "../utils/JsonUtils.hpp"
#include "../utils/JsonWriter.hpp"

#include <simdjson.h>

#include <algorithm>
#include <cstdint>
#include <format>
#include <mutex>
#include <optional>
#include <string>
#include <string_view>
#include <unordered_map>
#include <utility>
#include <vector>

namespace core::tools::schema {
namespace {

using Element = simdjson::dom::element;
using Object = simdjson::dom::object;

[[nodiscard]] bool is_schema_name_map(std::string_view key) noexcept;

/// How canonical JSON orders the keys of an object.
enum class KeyOrder {
    Sorted, ///< Every object, so equal documents have equal text.
    /// Keyword objects are sorted, but the members of `properties` (and the
    /// other name maps) keep their declared order. Models write arguments in
    /// schema order, so `old_string` must precede `new_string` and `file_path`
    /// its payload.
    DeclaredNameMaps,
};

void write_canonical(core::utils::JsonWriter& writer,
                     Element value,
                     KeyOrder order = KeyOrder::Sorted,
                     bool in_name_map = false);

void write_canonical_object(core::utils::JsonWriter& writer,
                            Object object,
                            KeyOrder order,
                            bool in_name_map) {
    std::vector<std::pair<std::string, Element>> fields;
    for (const auto field : object) {
        fields.emplace_back(std::string(field.key), field.value);
    }
    if (order == KeyOrder::Sorted || !in_name_map) {
        std::ranges::sort(fields, {}, &std::pair<std::string, Element>::first);
    }

    auto scope = writer.object();
    for (std::size_t i = 0; i < fields.size(); ++i) {
        if (i > 0) writer.comma();
        writer.key(fields[i].first);
        const bool child_is_name_map =
            order == KeyOrder::DeclaredNameMaps && !in_name_map
            && is_schema_name_map(fields[i].first);
        write_canonical(writer, fields[i].second, order, child_is_name_map);
    }
}

void write_canonical_array(core::utils::JsonWriter& writer,
                           simdjson::dom::array array,
                           KeyOrder order) {
    auto scope = writer.array();
    bool first = true;
    for (Element item : array) {
        if (!first) writer.comma();
        write_canonical(writer, item, order);
        first = false;
    }
}

void write_canonical(core::utils::JsonWriter& writer,
                     Element value,
                     KeyOrder order,
                     bool in_name_map) {
    Object object;
    if (value.get(object) == simdjson::SUCCESS) {
        write_canonical_object(writer, object, order, in_name_map);
        return;
    }
    simdjson::dom::array array;
    if (value.get(array) == simdjson::SUCCESS) {
        write_canonical_array(writer, array, order);
        return;
    }
    // A string straight into the writer: to_string() built each value in a
    // temporary first, a full copy of a write_file payload. DOM strings are
    // valid UTF-8, where str() escapes exactly like simdjson's serializer.
    if (std::string_view text; value.get(text) == simdjson::SUCCESS) {
        writer.str(text);
        return;
    }
    writer.raw(simdjson::to_string(value));
}

enum class StructuralRole {
    Schema,  ///< JSON Schema object: "description" is an annotation keyword.
    NameMap, ///< properties / $defs / etc: keys are names, not keywords.
};

void write_structural(core::utils::JsonWriter& writer,
                      Element value,
                      StructuralRole role);

[[nodiscard]] bool is_schema_name_map(std::string_view key) noexcept {
    return key == "properties"
        || key == "patternProperties"
        || key == "$defs"
        || key == "definitions"
        || key == "dependentSchemas";
}

void write_structural_object(core::utils::JsonWriter& writer,
                             Object object,
                             StructuralRole role) {
    std::vector<std::pair<std::string, Element>> fields;
    for (const auto field : object) {
        // Strip the annotation keyword only. A property actually named
        // "description" lives in a NameMap and must stay in the fingerprint.
        if (role == StructuralRole::Schema && field.key == "description") {
            continue;
        }
        fields.emplace_back(std::string(field.key), field.value);
    }
    std::ranges::sort(fields, {}, &std::pair<std::string, Element>::first);

    auto scope = writer.object();
    for (std::size_t i = 0; i < fields.size(); ++i) {
        if (i > 0) writer.comma();
        writer.key(fields[i].first);
        const auto child_role =
            (role == StructuralRole::Schema && is_schema_name_map(fields[i].first))
                ? StructuralRole::NameMap
                : StructuralRole::Schema;
        write_structural(writer, fields[i].second, child_role);
    }
}

void write_structural(core::utils::JsonWriter& writer,
                      Element value,
                      StructuralRole role) {
    Object object;
    if (value.get(object) == simdjson::SUCCESS) {
        write_structural_object(writer, object, role);
        return;
    }
    simdjson::dom::array array;
    if (value.get(array) == simdjson::SUCCESS) {
        auto scope = writer.array();
        bool first = true;
        for (Element item : array) {
            if (!first) writer.comma();
            write_structural(writer, item, StructuralRole::Schema);
            first = false;
        }
        return;
    }
    writer.raw(simdjson::to_string(value));
}

[[nodiscard]] std::string canonicalize_json(std::string_view json) {
    simdjson::dom::parser parser;
    parser.number_as_string(true);
    simdjson::padded_string padded(json);
    Element root;
    if (parser.parse(padded).get(root) != simdjson::SUCCESS) {
        return std::string(json);
    }
    core::utils::JsonWriter writer(json.size() + 128);
    write_canonical(writer, root);
    return std::move(writer).take();
}

/// canonicalize_json for a tool's input schema: see KeyOrder::DeclaredNameMaps.
[[nodiscard]] std::string canonicalize_schema_json(std::string_view json) {
    simdjson::dom::parser parser;
    parser.number_as_string(true);
    simdjson::padded_string padded(json);
    Element root;
    if (parser.parse(padded).get(root) != simdjson::SUCCESS) {
        return std::string(json);
    }
    core::utils::JsonWriter writer(json.size() + 128);
    write_canonical(writer, root, KeyOrder::DeclaredNameMaps);
    return std::move(writer).take();
}

/// Parameter path relative to the argument root: "$.items[2].path" becomes
/// "items[2].path". Paths that do not start at the root are kept verbatim.
[[nodiscard]] std::string relative_path(std::string_view path) {
    constexpr std::string_view kRootPrefix = "$.";
    if (path.starts_with(kRootPrefix)) {
        return std::string(path.substr(kRootPrefix.size()));
    }
    if (path == "$") {
        return {};
    }
    return std::string(path);
}

[[nodiscard]] ArgumentIssue make_issue(ArgumentIssueCode code,
                                       std::string parameter,
                                       std::vector<std::string> allowed,
                                       std::string message) {
    return ArgumentIssue{
        .code = code,
        .parameter = std::move(parameter),
        .allowed = std::move(allowed),
        .message = std::move(message),
    };
}

/// Property names declared by an object schema, deterministically ordered.
[[nodiscard]] std::vector<std::string> property_names(Object schema) {
    Object properties;
    if (schema["properties"].get(properties) != simdjson::SUCCESS) {
        return {};
    }
    std::vector<std::string> names;
    names.reserve(properties.size());
    for (const auto field : properties) {
        names.emplace_back(field.key);
    }
    std::ranges::sort(names);
    return names;
}

/// String values declared by an enum schema, in declaration order. Non-string
/// enum members are omitted: they cannot participate in text guidance.
[[nodiscard]] std::vector<std::string> enum_string_values(Object schema) {
    simdjson::dom::array enum_values;
    if (schema["enum"].get(enum_values) != simdjson::SUCCESS) {
        return {};
    }
    std::vector<std::string> values;
    for (Element candidate : enum_values) {
        std::string_view value;
        if (candidate.get(value) == simdjson::SUCCESS) {
            values.emplace_back(value);
        }
    }
    return values;
}

/// Type tokens declared by a schema's "type" member (string or array form).
[[nodiscard]] std::vector<std::string> declared_type_tokens(Element schema_element) {
    Object schema;
    if (schema_element.get(schema) != simdjson::SUCCESS) {
        return {};
    }
    std::vector<std::string> tokens;
    if (std::string_view type;
        schema["type"].get(type) == simdjson::SUCCESS) {
        tokens.emplace_back(type);
        return tokens;
    }
    simdjson::dom::array types;
    if (schema["type"].get(types) == simdjson::SUCCESS) {
        for (Element item : types) {
            std::string_view candidate;
            if (item.get(candidate) == simdjson::SUCCESS) {
                tokens.emplace_back(candidate);
            }
        }
    }
    return tokens;
}

[[nodiscard]] std::optional<std::uint64_t> nonnegative_integer_keyword(
    Object schema,
    std::string_view key) {
    std::uint64_t value = 0;
    if (schema[key].get(value) != simdjson::SUCCESS) return std::nullopt;
    return value;
}

[[nodiscard]] std::optional<ArgumentIssue> validate_count_bounds(
    std::size_t actual,
    Object schema,
    std::string_view path,
    std::string_view unit,
    std::string_view minimum_key,
    std::string_view maximum_key) {
    std::optional<ArgumentIssue> issue;
    if (const auto minimum = nonnegative_integer_keyword(schema, minimum_key);
        minimum.has_value() && actual < *minimum) {
        issue = make_issue(
            ArgumentIssueCode::ConstraintViolation,
            relative_path(path),
            {},
            std::format("{} must contain at least {} {}{}",
                        path,
                        *minimum,
                        unit,
                        *minimum == 1 ? "" : "s"));
    } else if (const auto maximum = nonnegative_integer_keyword(schema, maximum_key);
               maximum.has_value() && actual > *maximum) {
        issue = make_issue(
            ArgumentIssueCode::ConstraintViolation,
            relative_path(path),
            {},
            std::format("{} must contain at most {} {}{}",
                        path,
                        *maximum,
                        unit,
                        *maximum == 1 ? "" : "s"));
    }
    if (issue) issue->actual_size = actual;
    return issue;
}

} // namespace

namespace detail {

bool schema_accepts_type(Element schema, std::string_view wanted) {
    Object object;
    if (schema.get(object) != simdjson::SUCCESS) return true;

    std::string_view type;
    if (object["type"].get(type) == simdjson::SUCCESS) return type == wanted;

    simdjson::dom::array types;
    if (object["type"].get(types) == simdjson::SUCCESS) {
        for (Element item : types) {
            std::string_view candidate;
            if (item.get(candidate) == simdjson::SUCCESS && candidate == wanted) {
                return true;
            }
        }
        return false;
    }

    for (const std::string_view combinator : {"anyOf", "oneOf"}) {
        simdjson::dom::array alternatives;
        if (object[combinator].get(alternatives) == simdjson::SUCCESS) {
            for (Element alternative : alternatives) {
                if (schema_accepts_type(alternative, wanted)) return true;
            }
            return false;
        }
    }
    return true;
}

std::string_view element_type_name(Element value) noexcept {
    switch (value.type()) {
        case simdjson::dom::element_type::ARRAY: return "array";
        case simdjson::dom::element_type::OBJECT: return "object";
        case simdjson::dom::element_type::INT64:
        case simdjson::dom::element_type::UINT64:
        case simdjson::dom::element_type::BIGINT: return "integer";
        case simdjson::dom::element_type::DOUBLE: return "number";
        case simdjson::dom::element_type::STRING: return "string";
        case simdjson::dom::element_type::BOOL: return "boolean";
        case simdjson::dom::element_type::NULL_VALUE: return "null";
    }
    return "unknown";
}

} // namespace detail

namespace {

using detail::element_type_name;
using detail::schema_accepts_type;
using detail::validate_value;

/// JSON Schema treats every integer as a number, so an integer value also
/// satisfies a schema declared as "number".
[[nodiscard]] bool schema_accepts_value_type(Element schema,
                                             std::string_view value_type) {
    return schema_accepts_type(schema, value_type)
        || (value_type == "integer" && schema_accepts_type(schema, "number"));
}

/**
 * Human-readable guidance appended to a type-mismatch message.
 *
 * The bare "$.edits must be array, got string" verdict tells a model what the
 * contract is but not what it did wrong, which is why the same mistake recurs.
 * Coercion already knows how a supplied string fails to become the declared
 * type, so the explanation is sourced from there rather than re-derived here.
 */
[[nodiscard]] std::string type_mismatch_detail(Element value,
                                               std::string_view expected_type) {
    std::string_view text;
    if (value.get(text) != simdjson::SUCCESS) return {};
    return explain_string_value(text, expected_type);
}

[[nodiscard]] std::optional<ArgumentIssue> validate_combinators(
    Element value,
    Object schema,
    std::string_view path) {
    simdjson::dom::array all_of;
    if (schema["allOf"].get(all_of) == simdjson::SUCCESS) {
        for (Element candidate : all_of) {
            if (auto error = validate_value(value, candidate, path)) return error;
        }
    }

    for (const auto& [keyword, exact] : {
             std::pair<std::string_view, bool>{"anyOf", false},
             std::pair<std::string_view, bool>{"oneOf", true}}) {
        simdjson::dom::array alternatives;
        if (schema[keyword].get(alternatives) != simdjson::SUCCESS) continue;
        std::size_t matches = 0;
        std::size_t matching_type_branches = 0;
        std::optional<ArgumentIssue> matching_type_error;
        const auto value_type = element_type_name(value);
        for (Element candidate : alternatives) {
            const bool matching_type = schema_accepts_value_type(candidate, value_type);
            if (matching_type) ++matching_type_branches;
            if (auto error = validate_value(value, candidate, path)) {
                if (matching_type) {
                    matching_type_error = std::move(*error);
                }
            } else {
                ++matches;
            }
        }
        if ((exact && matches != 1) || (!exact && matches == 0)) {
            // Union branches often differ only by shape (for example, a read
            // path can be one string or an array of strings). If the supplied
            // value selected exactly one branch by type but failed that
            // branch's own constraint, preserve the actionable nested error.
            // If several branches share the type, no branch was selected and
            // reporting one arbitrary branch's error would be misleading.
            if (matches == 0 && matching_type_branches == 1
                && matching_type_error.has_value()) {
                return matching_type_error;
            }
            return make_issue(
                ArgumentIssueCode::CombinatorMismatch,
                relative_path(path),
                {},
                std::format("{} does not satisfy {}", path, keyword));
        }
    }
    return std::nullopt;
}

[[nodiscard]] std::optional<ArgumentIssue> validate_object(
    Object value,
    Object schema,
    std::string_view path) {
    // Unknown arguments are reported before missing required properties: when
    // a model renames a parameter both conditions hold at once, and the
    // rename (unknown argument) is the actionable diagnosis — recovery
    // machinery relies on this precedence to infer replacement lessons.
    Object properties;
    const bool has_properties = schema["properties"].get(properties) == simdjson::SUCCESS;
    bool allow_additional = true;
    core::utils::json::ignore_error(schema["additionalProperties"].get(allow_additional));
    Element additional_schema;
    const bool has_additional_schema =
        schema["additionalProperties"].get(additional_schema) == simdjson::SUCCESS
        && additional_schema.type() == simdjson::dom::element_type::OBJECT;

    for (const auto field : value) {
        Element field_schema;
        const bool known = has_properties
            && properties[field.key].get(field_schema) == simdjson::SUCCESS;
        const std::string child_path = std::format("{}.{}", path, field.key);
        if (known) {
            if (auto error = validate_value(field.value, field_schema, child_path)) return error;
        } else if (has_additional_schema) {
            if (auto error = validate_value(field.value, additional_schema, child_path)) return error;
        } else if (!allow_additional) {
            return make_issue(
                ArgumentIssueCode::UnknownArgument,
                relative_path(child_path),
                property_names(schema),
                std::format("Unknown argument '{}' at {}", field.key, path));
        }
    }

    simdjson::dom::array required;
    if (schema["required"].get(required) == simdjson::SUCCESS) {
        for (Element item : required) {
            std::string_view name;
            if (item.get(name) != simdjson::SUCCESS) continue;
            Element ignored;
            if (value[name].get(ignored) != simdjson::SUCCESS) {
                return make_issue(
                    ArgumentIssueCode::MissingRequired,
                    relative_path(std::format("{}.{}", path, name)),
                    property_names(schema),
                    std::format("{} is missing required property '{}'", path, name));
            }
        }
    }
    return std::nullopt;
}

} // namespace

namespace detail {

std::optional<ArgumentIssue> validate_value(
    Element value,
    Element schema_element,
    std::string_view path) {
    Object schema;
    if (schema_element.get(schema) != simdjson::SUCCESS) return std::nullopt;
    if (auto error = validate_combinators(value, schema, path)) return error;

    const std::string_view actual = element_type_name(value);
    if (!schema_accepts_value_type(schema_element, actual)) {
        const std::string expected =
            core::utils::json::string_field(schema, "type", "a valid schema type");
        const bool stringified_container = actual == "string"
            && (expected == "array" || expected == "object");
        return make_issue(
            stringified_container ? ArgumentIssueCode::StringifiedContainer
                                  : ArgumentIssueCode::TypeMismatch,
            relative_path(path),
            declared_type_tokens(schema_element),
            std::format("{} must be {}, got {}{}",
                        path,
                        expected,
                        actual,
                        type_mismatch_detail(value, expected)));
    }

    std::string_view text;
    if (value.get(text) == simdjson::SUCCESS) {
        if (auto error = validate_count_bounds(
                text.size(), schema, path, "character", "minLength", "maxLength")) {
            return error;
        }
    }

    simdjson::dom::array enum_values;
    if (schema["enum"].get(enum_values) == simdjson::SUCCESS) {
        const std::string canonical_value = canonicalize_json(simdjson::to_string(value));
        bool matched = false;
        for (Element candidate : enum_values) {
            if (canonicalize_json(simdjson::to_string(candidate)) == canonical_value) {
                matched = true;
                break;
            }
        }
        if (!matched) {
            return make_issue(
                ArgumentIssueCode::EnumMismatch,
                relative_path(path),
                enum_string_values(schema),
                std::format("{} is not one of the allowed values", path));
        }
    }

    Element constant;
    if (schema["const"].get(constant) == simdjson::SUCCESS
        && canonicalize_json(simdjson::to_string(constant))
            != canonicalize_json(simdjson::to_string(value))) {
        return make_issue(
            ArgumentIssueCode::ConstMismatch,
            relative_path(path),
            {},
            std::format("{} does not match the required constant", path));
    }

    Object object;
    if (value.get(object) == simdjson::SUCCESS) {
        return validate_object(object, schema, path);
    }

    simdjson::dom::array array;
    if (value.get(array) == simdjson::SUCCESS) {
        if (auto error = validate_count_bounds(
                array.size(), schema, path, "item", "minItems", "maxItems")) {
            return error;
        }
        Element items;
        if (schema["items"].get(items) == simdjson::SUCCESS) {
            std::size_t index = 0;
            for (Element item : array) {
                if (auto error = validate_value(
                        item, items, std::format("{}[{}]", path, index))) {
                    return error;
                }
                ++index;
            }
        }
    }
    return std::nullopt;
}

} // namespace detail

namespace {

[[nodiscard]] bool is_required(Object schema, std::string_view name) {
    simdjson::dom::array required;
    if (schema["required"].get(required) != simdjson::SUCCESS) return false;
    for (Element item : required) {
        std::string_view value;
        if (item.get(value) == simdjson::SUCCESS && value == name) return true;
    }
    return false;
}

/// Structural recursion guard for null stripping; argument payloads are far
/// shallower than this, and a hostile nesting depth simply stops being pruned.
constexpr std::size_t kMaxStripDepth = 16;

void write_without_optional_nulls(core::utils::JsonWriter& writer,
                                  Element value,
                                  Element schema_element,
                                  std::size_t depth);

/**
 * Emits an object with the members that are only standing in for absence
 * removed.
 *
 * Providers represent an unused optional with an explicit null, and a strict
 * (constrained-decoding) schema makes that the *only* way to express omission.
 * Both cases must reduce to the same payload as leaving the member out, at any
 * depth — a nested optional is no less optional than a top-level one. A
 * property that genuinely accepts null keeps it: there null is a value
 * (clear/reset), not an omission.
 */
void write_object_without_optional_nulls(core::utils::JsonWriter& writer,
                                         Object value,
                                         Object schema,
                                         std::size_t depth) {
    std::vector<std::pair<std::string, Element>> fields;
    for (const auto field : value) {
        const bool is_null = field.value.type() == simdjson::dom::element_type::NULL_VALUE;
        Element property;
        const bool declared = schema["properties"][field.key].get(property)
            == simdjson::SUCCESS;
        if (is_null && declared && !is_required(schema, field.key)
            && !schema_accepts_type(property, "null")) {
            continue;
        }
        fields.emplace_back(std::string(field.key), field.value);
    }
    std::ranges::sort(fields, {}, &std::pair<std::string, Element>::first);

    auto scope = writer.object();
    for (std::size_t i = 0; i < fields.size(); ++i) {
        if (i > 0) writer.comma();
        writer.key(fields[i].first);
        Element property_schema;
        if (schema["properties"][fields[i].first].get(property_schema)
            == simdjson::SUCCESS) {
            write_without_optional_nulls(writer, fields[i].second, property_schema, depth);
        } else {
            write_canonical(writer, fields[i].second);
        }
    }
}

void write_without_optional_nulls(core::utils::JsonWriter& writer,
                                  Element value,
                                  Element schema_element,
                                  std::size_t depth) {
    Object schema;
    if (depth >= kMaxStripDepth || schema_element.get(schema) != simdjson::SUCCESS) {
        write_canonical(writer, value);
        return;
    }

    if (Object object; value.get(object) == simdjson::SUCCESS) {
        write_object_without_optional_nulls(writer, object, schema, depth + 1);
        return;
    }

    simdjson::dom::array array;
    Element items;
    if (value.get(array) != simdjson::SUCCESS
        || schema["items"].get(items) != simdjson::SUCCESS) {
        write_canonical(writer, value);
        return;
    }
    auto scope = writer.array();
    bool first = true;
    for (Element item : array) {
        if (!first) writer.comma();
        first = false;
        write_without_optional_nulls(writer, item, items, depth + 1);
    }
}

/// @p source_bytes sizes the result, which is rarely longer than its source,
/// and SIMDJSON_PADDING more lets later parses of it skip the padding copy.
[[nodiscard]] std::string strip_optional_nulls(Object arguments,
                                               Object schema,
                                               std::size_t source_bytes) {
    core::utils::JsonWriter writer(source_bytes + simdjson::SIMDJSON_PADDING);
    write_object_without_optional_nulls(writer, arguments, schema, 0);
    return std::move(writer).take();
}

} // namespace

std::string_view issue_code_name(ArgumentIssueCode code) noexcept {
    switch (code) {
        case ArgumentIssueCode::InvalidJson: return "invalid_json";
        case ArgumentIssueCode::NotAnObject: return "not_an_object";
        case ArgumentIssueCode::SchemaInvalid: return "schema_invalid";
        case ArgumentIssueCode::NormalizeFailed: return "normalize_failed";
        case ArgumentIssueCode::UnknownArgument: return "unknown_argument";
        case ArgumentIssueCode::MissingRequired: return "missing_required";
        case ArgumentIssueCode::TypeMismatch: return "type_mismatch";
        case ArgumentIssueCode::StringifiedContainer: return "stringified_container";
        case ArgumentIssueCode::EnumMismatch: return "enum_mismatch";
        case ArgumentIssueCode::ConstMismatch: return "const_mismatch";
        case ArgumentIssueCode::ConstraintViolation: return "constraint_violation";
        case ArgumentIssueCode::CombinatorMismatch: return "combinator_mismatch";
    }
    return "unknown";
}

namespace {

/// Everything compute_canonical_input_schema reads from @p definition,
/// unambiguously joined.
[[nodiscard]] std::string canonical_schema_key(const ToolDefinition& definition) {
    std::string key;
    const auto field = [&key](std::string_view value) {
        key += std::to_string(value.size());
        key += ':';
        key += value;
    };
    if (!definition.input_schema.empty()) {
        key += 'S';
        field(definition.input_schema);
        return key;
    }
    key += 'P';
    for (const auto& parameter : definition.parameters) {
        field(parameter.name);
        field(parameter.type);
        field(parameter.description);
        field(parameter.schema);
        field(parameter.items_schema);
        key += parameter.required ? '1' : '0';
    }
    return key;
}

/// Remembers recent canonical schemas by the key canonical_schema_key()
/// gives. Thread-safe; it holds results, never decides them.
class CanonicalSchemaMemo {
public:
    template <typename Compute>
    [[nodiscard]] std::string get_or_compute(std::string key, Compute&& compute) {
        {
            std::lock_guard lock(mutex_);
            if (const auto found = schemas_.find(key); found != schemas_.end()) {
                return found->second;
            }
        }
        std::string schema = std::forward<Compute>(compute)();
        std::lock_guard lock(mutex_);
        if (schemas_.size() >= kMaxEntries) schemas_.clear();
        schemas_.emplace(std::move(key), schema);
        return schema;
    }

private:
    /// Several sets of tools (subagents, MCP servers) stay well under this;
    /// past it the memo starts over rather than tracking recency.
    static constexpr std::size_t kMaxEntries = 256;
    std::mutex mutex_;
    std::unordered_map<std::string, std::string> schemas_;
};

CanonicalSchemaMemo& canonical_schema_memo() {
    static CanonicalSchemaMemo memo;
    return memo;
}

} // namespace

std::string canonical_input_schema(const ToolDefinition& definition) {
    return canonical_schema_memo().get_or_compute(
        canonical_schema_key(definition),
        [&definition] { return detail::compute_canonical_input_schema(definition); });
}

std::size_t declaration_chars(const ToolDefinition& definition) {
    return definition.name.size() + definition.description.size()
        + canonical_input_schema(definition).size();
}

std::string detail::compute_canonical_input_schema(const ToolDefinition& definition) {
    if (!definition.input_schema.empty()) {
        return canonicalize_schema_json(core::utils::json::schema::ensure_property_types(
            definition.input_schema,
            core::utils::json::schema::RootRole::Container));
    }

    core::utils::JsonWriter writer(512);
    {
        auto root = writer.object();
        writer.kv_str("type", "object").comma().key("properties");
        {
            auto properties = writer.object();
            for (std::size_t i = 0; i < definition.parameters.size(); ++i) {
                if (i > 0) writer.comma();
                const auto& parameter = definition.parameters[i];
                writer.key(parameter.name);
                if (!parameter.schema.empty()) {
                    writer.raw(core::utils::json::schema::ensure_property_types(
                        parameter.schema,
                        core::utils::json::schema::RootRole::Property));
                    continue;
                }
                auto property = writer.object();
                writer.kv_str("type", parameter.type);
                if (!parameter.description.empty()) {
                    writer.comma().kv_str("description", parameter.description);
                }
                if (!parameter.items_schema.empty()) {
                    writer.comma().kv_raw("items", parameter.items_schema);
                }
            }
        }
        writer.comma().key("required");
        {
            auto required = writer.array();
            bool first = true;
            for (const auto& parameter : definition.parameters) {
                if (!parameter.required) continue;
                if (!first) writer.comma();
                writer.str(parameter.name);
                first = false;
            }
        }
        writer.comma().kv_bool("additionalProperties", false);
    }
    return canonicalize_schema_json(std::move(writer).take());
}

std::string structural_input_schema(const ToolDefinition& definition) {
    simdjson::dom::parser parser;
    parser.number_as_string(true);
    const std::string canonical = canonical_input_schema(definition);
    simdjson::padded_string padded(canonical);
    Element root;
    if (parser.parse(padded).get(root) != simdjson::SUCCESS) {
        return canonical;
    }
    core::utils::JsonWriter writer(canonical.size() + 64);
    write_structural(writer, root, StructuralRole::Schema);
    return std::move(writer).take();
}

std::expected<std::string, ArgumentIssue> validate_arguments(
    const ToolDefinition& definition,
    std::string_view raw_arguments) {
    // Arguments can be megabytes (a whole file for write_file). They are
    // parsed unpadded, so never copied, and the normalized payload reuses the
    // same parser: its buffers are already sized for this document, so the
    // second parse touches no new memory.
    const std::string_view arguments_json = raw_arguments.empty() ? "{}" : raw_arguments;
    const std::string schema_json = canonical_input_schema(definition);

    simdjson::dom::parser arguments_parser;
    arguments_parser.number_as_string(true);
    Element arguments_root;
    if (arguments_parser.parse_unpadded(arguments_json).get(arguments_root) != simdjson::SUCCESS) {
        return std::unexpected(make_issue(
            ArgumentIssueCode::InvalidJson,
            {},
            {},
            "arguments are not valid JSON"
                + explain_unparsable_arguments(arguments_json)));
    }
    Object arguments;
    if (arguments_root.get(arguments) != simdjson::SUCCESS) {
        return std::unexpected(make_issue(
            ArgumentIssueCode::NotAnObject, {}, {}, "arguments must be a JSON object"));
    }

    simdjson::dom::parser schema_parser;
    schema_parser.number_as_string(true);
    Element schema_root;
    Object schema_object;
    if (schema_parser.parse(schema_json).get(schema_root) != simdjson::SUCCESS
        || schema_root.get(schema_object) != simdjson::SUCCESS) {
        return std::unexpected(make_issue(
            ArgumentIssueCode::SchemaInvalid, {}, {}, "tool has an invalid input schema"));
    }

    // Not const: it is returned by move, and the tool parses it in place.
    std::string normalized =
        strip_optional_nulls(arguments, schema_object, arguments_json.size());
    // arguments_root is dead from here on: the parser is reused below.
    Element normalized_root;
    if (arguments_parser.parse(normalized).get(normalized_root) != simdjson::SUCCESS) {
        return std::unexpected(make_issue(
            ArgumentIssueCode::NormalizeFailed, {}, {}, "failed to normalize arguments"));
    }
    if (auto error = detail::validate_value(normalized_root, schema_root, "$")) {
        // Try-validate-then-coerce: a payload that already satisfies the
        // contract is never rewritten, so coercion cannot disturb correct
        // calls. coerce_arguments() returns a value only when the rewritten
        // payload validates completely, which keeps this verdict authoritative.
        if (auto coerced = coerce_arguments(normalized, schema_json)) {
            // Coerced arguments re-enter the pipeline in the same canonical
            // form every other accepted payload has, so downstream identity
            // (deduplication, replay, recovery bookkeeping) stays stable.
            return canonicalize_json(*coerced);
        }
        return std::unexpected(std::move(*error));
    }
    return normalized;
}

std::expected<std::string, std::string> normalize_arguments(
    const ToolDefinition& definition,
    std::string_view raw_arguments) {
    auto result = validate_arguments(definition, raw_arguments);
    if (!result.has_value()) {
        return std::unexpected(std::move(result.error().message));
    }
    return std::expected<std::string, std::string>{
        std::in_place, std::move(*result)};
}

} // namespace core::tools::schema
