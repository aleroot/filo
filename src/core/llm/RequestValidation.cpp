#include "RequestValidation.hpp"

#include <cstdint>
#include <filesystem>
#include <format>
#include <optional>

namespace core::llm {

namespace {

[[nodiscard]] std::optional<std::uintmax_t> local_file_size(const std::string& path) noexcept {
    std::error_code ec;
    const auto size = std::filesystem::file_size(path, ec);
    if (ec) return std::nullopt;
    return size;
}

void validate_videos(const ChatRequest& request, bool can_upload_video,
                     std::uintmax_t max_inline_video_bytes,
                     std::vector<std::string>& errors) {
    for (const auto& msg : request.messages) {
        for (const auto& part : msg.content_parts) {
            if (part.type != ContentPartType::Video || part.media_file().empty()) {
                continue;
            }
            // A video that can no longer be read is sent as a note saying so,
            // as an image is: history is resent every turn, so refusing the
            // request would refuse every later turn too.
            const auto size = local_file_size(part.media_file());
            if (!size.has_value() || *size == 0) {
                continue;
            }
            if (*size > kMaxLocalVideoBytes) {
                errors.push_back(std::format(
                    "video input file '{}' is {} bytes, which exceeds the {} MB limit",
                    part.path,
                    *size,
                    kMaxLocalVideoBytes / (1024ULL * 1024ULL)));
            } else if (!can_upload_video && *size > max_inline_video_bytes) {
                errors.push_back(std::format(
                    "video input file '{}' is {} bytes; this provider can only inline videos up to {} MB",
                    part.path,
                    *size,
                    max_inline_video_bytes / (1024ULL * 1024ULL)));
            }
        }
    }
}

} // namespace

std::vector<std::string> validate_request_against(
    const ChatRequest& request, const ModelInfo& card, bool can_upload_video,
    std::uintmax_t max_inline_video_bytes) {
    std::vector<std::string> errors;

    // Absence is evidence of non-support only for an exhaustive capability
    // catalog. Sparse provider APIs (OpenAI, xAI, Ollama, and compatible
    // gateways) commonly advertise a useful subset and omit the rest.
    const bool can_reliably_deny_capabilities = card.capabilities_complete;

    if (request.max_tokens.has_value()) {
        const int effective_max = card.effective_max_tokens();
        if ((effective_max > 0 && *request.max_tokens > effective_max)
            || *request.max_tokens < card.constraints.max_tokens_min) {
            errors.push_back(std::format(
                "max_tokens {} exceeds model limit of {}",
                *request.max_tokens, effective_max));
        }
    }

    if (request.temperature.has_value()
        && !card.validate_parameter("temperature", *request.temperature)
        && card.constraints.temperature) {
        errors.push_back(std::format(
            "temperature {} is outside valid range [{}, {}]",
            *request.temperature,
            card.constraints.temperature->min,
            card.constraints.temperature->max));
    }

    if (can_reliably_deny_capabilities) {
        if (!request.tools.empty() && !card.supports(ModelCapability::FunctionCalling)) {
            errors.push_back("model does not support function calling");
        }
        if (request.response_format.is_structured() && !card.supports(ModelCapability::JsonMode)) {
            errors.push_back("model does not support structured outputs (JSON mode)");
        }
        if (request_has_image_input(request) && !card.supports(ModelCapability::Vision)) {
            errors.push_back("model does not support image input");
        }
        if (request_has_video_input(request) && !card.supports(ModelCapability::VideoInput)) {
            errors.push_back("model does not support video input");
        }
        if (request_has_audio_input(request) && !card.supports(ModelCapability::AudioInput)) {
            errors.push_back("model does not support audio input");
        }
    }

    validate_videos(request, can_upload_video, max_inline_video_bytes, errors);
    return errors;
}

} // namespace core::llm
