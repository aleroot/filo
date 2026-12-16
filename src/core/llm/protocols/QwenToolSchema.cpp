#include "QwenToolSchema.hpp"

#include "core/utils/JsonWriter.hpp"

#include <simdjson.h>

#include <algorithm>
#include <initializer_list>
#include <vector>

namespace core::llm::protocols {

namespace {

using core::utils::JsonWriter;

[[nodiscard]] bool is_one_of(std::string_view key, std::initializer_list<std::string_view> keys) {
    return std::ranges::find(keys, key) != keys.end();
}

/// Keywords whose value is JSON data, not a nested schema.
[[nodiscard]] bool holds_data(std::string_view key) {
    return is_one_of(key, {"const", "default", "enum", "example", "examples"});
}

/// Keywords whose value maps names to schemas: the names are not keywords.
[[nodiscard]] bool holds_named_schemas(std::string_view key) {
    return is_one_of(key, {"properties", "patternProperties", "$defs", "definitions",
                           "dependencies", "dependentSchemas", "dependentRequired"});
}

/// Whether any schema level uses unevaluatedProperties. An explicit
/// additionalProperties annotates keys unevaluatedProperties can observe
/// through applicators and references, so such a schema is never opened.
[[nodiscard]] bool uses_unevaluated_properties(simdjson::dom::element element) {
    simdjson::dom::array array;
    if (element.get(array) == simdjson::SUCCESS) {
        return std::ranges::any_of(array, uses_unevaluated_properties);
    }
    simdjson::dom::object object;
    if (element.get(object) != simdjson::SUCCESS) return false;
    for (const auto field : object) {
        if (field.key == "unevaluatedProperties") return true;
        if (holds_data(field.key)) continue;
        simdjson::dom::object map;
        if (holds_named_schemas(field.key) && field.value.get(map) == simdjson::SUCCESS) {
            for (const auto entry : map) {
                if (uses_unevaluated_properties(entry.value)) return true;
            }
        } else if (uses_unevaluated_properties(field.value)) {
            return true;
        }
    }
    return false;
}

class SchemaRelaxer {
public:
    SchemaRelaxer(JsonWriter& writer, bool open_undeclared_objects)
        : writer_(writer), open_undeclared_objects_(open_undeclared_objects) {}

    void write(simdjson::dom::element element) {
        simdjson::dom::object object;
        simdjson::dom::array array;
        if (element.get(object) == simdjson::SUCCESS) {
            write_object(object);
        } else if (element.get(array) == simdjson::SUCCESS) {
            auto scope = writer_.array();
            bool first = true;
            for (const auto item : array) {
                if (!first) writer_.comma();
                first = false;
                write(item);
            }
        } else {
            writer_.raw(simdjson::to_string(element));
        }
    }

private:
    void write_object(simdjson::dom::object object) {
        simdjson::dom::object properties;
        const bool has_properties = object["properties"].get(properties) == simdjson::SUCCESS;
        std::vector<std::string_view> required;
        if (simdjson::dom::array list; object["required"].get(list) == simdjson::SUCCESS) {
            for (const auto item : list) {
                if (std::string_view name; item.get(name) == simdjson::SUCCESS) required.push_back(name);
            }
        }
        bool has_optional = false;
        bool has_empty_properties = has_properties;
        if (has_properties) {
            for (const auto field : properties) {
                has_empty_properties = false;
                has_optional = has_optional || std::ranges::find(required, field.key) == required.end();
            }
        }
        bool can_be_object = true;
        if (simdjson::dom::element type; object["type"].get(type) == simdjson::SUCCESS) {
            std::string_view single;
            simdjson::dom::array several;
            if (type.get(single) == simdjson::SUCCESS) {
                can_be_object = single == "object";
            } else if (type.get(several) == simdjson::SUCCESS) {
                can_be_object = std::ranges::any_of(several, [](simdjson::dom::element item) {
                    std::string_view name;
                    return item.get(name) == simdjson::SUCCESS && name == "object";
                });
            }
        }
        const bool has_no_declared_properties = has_empty_properties
            || (can_be_object && object["properties"].error() == simdjson::NO_SUCH_FIELD);
        const bool open = open_undeclared_objects_ && can_be_object && has_properties
            && !has_empty_properties
            && object["additionalProperties"].error() == simdjson::NO_SUCH_FIELD;

        auto scope = writer_.object();
        bool first = true;
        for (const auto field : object) {
            const std::string_view key = field.key;
            if (is_one_of(key, {"$schema", "$id", "uniqueItems"})) continue;
            if (key == "properties" && has_empty_properties) continue;
            if (is_one_of(key, {"minLength", "maxLength", "minItems", "maxItems"})) {
                double limit = 0;
                if (field.value.get(limit) == simdjson::SUCCESS && limit >= 1999) continue;
            }
            if (key == "additionalProperties" && (has_optional || has_no_declared_properties)) {
                if (bool allowed = true; field.value.get(allowed) == simdjson::SUCCESS && !allowed) continue;
            }
            if (!first) writer_.comma();
            first = false;
            writer_.key(key);
            simdjson::dom::object map;
            if (holds_data(key)) {
                writer_.raw(simdjson::to_string(field.value));
            } else if (holds_named_schemas(key) && field.value.get(map) == simdjson::SUCCESS) {
                // A property literally named like a keyword survives.
                auto entries = writer_.object();
                bool first_entry = true;
                for (const auto entry : map) {
                    if (!first_entry) writer_.comma();
                    first_entry = false;
                    writer_.key(entry.key);
                    write(entry.value);
                }
            } else {
                write(field.value);
            }
        }
        if (open) {
            if (!first) writer_.comma();
            writer_.key("additionalProperties");
            writer_.raw("true");
        }
    }

    JsonWriter& writer_;
    bool open_undeclared_objects_;
};

} // namespace

std::string relax_qwen_tool_schema(std::string_view schema, QwenToolSchemaRelaxation relaxation) {
    simdjson::dom::parser parser;
    simdjson::padded_string padded(schema);
    simdjson::dom::element root;
    if (parser.parse(padded).get(root) != simdjson::SUCCESS) return std::string(schema);
    const bool open = relaxation.open_undeclared_objects && !uses_unevaluated_properties(root);
    JsonWriter writer(schema.size());
    SchemaRelaxer(writer, open).write(root);
    return std::move(writer).take();
}

} // namespace core::llm::protocols
