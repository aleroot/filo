#include "ToolResultMedia.hpp"

#include "../utils/JsonValue.hpp"

#include <format>

namespace core::tools {
namespace {

using core::llm::ContentPart;
using core::utils::JsonValue;

/// The part @p block stands for, or nullopt when its media type is not one
/// of its kind (an "image" block holding text, for instance).
[[nodiscard]] std::optional<ContentPart> media_part(const JsonValue& block,
                                                    std::string_view type,
                                                    std::size_t number,
                                                    std::string_view tool_name) {
    const auto* data = block.find("data");
    const auto* mime = block.find("mimeType");
    if (!data || !data->is_string() || data->as_string().empty() || !mime || !mime->is_string()) {
        return std::nullopt;
    }
    const std::string_view mime_type = mime->as_string();
    const bool image = type == "image";
    if (!mime_type.starts_with(image ? "image/" : "audio/")) return std::nullopt;

    auto url = core::llm::make_data_url(mime_type, data->as_string());
    auto part = image ? ContentPart::make_image_url(std::move(url))
                      : ContentPart::make_audio_url(std::move(url));
    part.mime_type = std::string(mime_type);
    part.path = std::format("{} {} returned by {}", type, number, tool_name);
    return part;
}

} // namespace

std::vector<ContentPart> take_result_media(std::string& result, std::string_view tool_name) {
    // Most results carry no media: skip parsing them.
    if (!result.contains(std::format("\"{}\"", kResultMediaField))) return {};
    auto envelope = JsonValue::parse(result);
    if (!envelope || !envelope->is_object()) return {};
    auto* blocks = envelope->find(kResultMediaField);
    if (!blocks || !blocks->is_array()) return {};

    std::vector<ContentPart> parts;
    JsonValue::Array kept;
    for (auto& block : blocks->items()) {
        const auto* type_field = block.find("type");
        const std::string_view type = type_field ? type_field->as_string() : std::string_view{};
        const auto* data = block.find("data");
        // Only inline bytes are media to attach; any other object stays data.
        if (!is_result_media_block(type) || !data || !data->is_string()) {
            kept.push_back(std::move(block));
            continue;
        }
        if (auto part = media_part(block, type, parts.size() + 1, tool_name)) {
            parts.push_back(std::move(*part));
            continue;
        }
        // Not sendable as what it claims to be: the model reads why.
        auto note = JsonValue::object();
        note.set("type", "text");
        note.set("text", std::format("<{} content omitted because its media type is not {}>",
                                     type, type == "image" ? "an image" : "audio"));
        kept.push_back(std::move(note));
    }
    if (kept.empty()) {
        envelope->erase(kResultMediaField);
    } else {
        *blocks = JsonValue(std::move(kept));
    }
    result = envelope->dump(0);
    return parts;
}

} // namespace core::tools
