#include "ReadTool.hpp"
#include "ToolNames.hpp"
#include "read/ImageFile.hpp"
#include "read/MediaFile.hpp"
#include "read/SerializedPathRecovery.hpp"
#include "ToolArgumentUtils.hpp"
#include "../logging/Logger.hpp"
#include "../utils/JsonUtils.hpp"
#include "../utils/JsonWriter.hpp"
#include <algorithm>
#include <cstdint>
#include <filesystem>
#include <format>
#include <optional>
#include <vector>

namespace core::tools {
namespace {
std::string error_json(std::string_view message) {
    // Workspace/argument helpers already return a complete error envelope.
    if (message.starts_with("{\"error\":")) return std::string(message);
    core::utils::JsonWriter writer;
    { auto object = writer.object(); writer.kv_str("error", message); }
    return std::move(writer).take();
}
bool uses_legacy_text_path(const read::Options& options) {
    if (options.paths.size() != 1 || !options.cell.empty() || !options.expected_digest.empty())
        return false;
    const auto& path = options.paths.front();
    if (path.contains("://")) return false;
    // A question still needs the envelope, if only to report that instruction
    // files are never answered from; everything else keeps the legacy shape.
    if (!options.question.empty()) return false;
    return options.view == "exact" || read::is_instruction_resource(path);
}
void write_selection(core::utils::JsonWriter& writer, const read::Options& options) {
    auto object = writer.object();
    if (!options.cell.empty()) writer.kv_str("cell", options.cell);
}
void write_unread(core::utils::JsonWriter& writer, const std::vector<read::UnreadPath>& unread) {
    auto array = writer.array();
    for (std::size_t i = 0; i < unread.size(); ++i) {
        if (i) writer.comma();
        auto item = writer.object();
        writer.kv_str("path", unread[i].path).comma().kv_str("error", unread[i].error);
    }
}
/// Serialized argument text in `path` is recovered only when no resource by
/// that literal name exists: a real file always wins over the heuristic.
std::optional<read::Options> recovered_read(const std::string& args, const read::Options& options,
                                            const core::context::SessionContext& context) {
    auto recovered = read::recover_serialized_path(args);
    if (!recovered) return std::nullopt;
    std::error_code ec;
    if (std::filesystem::exists(context.resolve_path(options.paths.front()), ec)) return std::nullopt;
    core::logging::info("read: recovered path '{}' from serialized argument text",
                        recovered->paths.front());
    return recovered;
}
/// The `kind: images` result for a batch of single-image results, or nullopt
/// when the batch would not fit one request's media budget: past that, each
/// image is read on its own as before.
std::optional<std::string> image_batch_result(const std::vector<std::string>& images) {
    if (images.size() > read::kMaxImageBatchCount) return std::nullopt;
    std::uintmax_t total = 0;
    for (const auto& image : images) {
        total += static_cast<std::uintmax_t>(
            core::utils::json::first_int64_field(image, {"bytes"}).value_or(0));
    }
    if (total > read::kMaxImageBatchBytes) return std::nullopt;

    core::utils::JsonWriter writer;
    {
        auto object = writer.object();
        writer.kv_str("kind", "images").comma().key("images");
        {
            auto array = writer.array();
            for (std::size_t i = 0; i < images.size(); ++i) {
                if (i) writer.comma();
                writer.raw(images[i]);
            }
        }
        writer.comma().kv_str("content", std::format(
            "[{} images are attached to this result as image input, in the order of path; "
            "if you cannot see them, the active model does not accept images.]",
            images.size()));
    }
    return std::move(writer).take();
}
/// Local images are returned as images, whatever view was asked for: no text
/// view of their bytes would help. Several paths that are all images come
/// back together. Anything that does not resolve falls through, so the text
/// path reports the error it always has.
std::optional<std::string> read_image(const read::Options& options,
                                      const core::context::SessionContext& context) {
    if (options.paths.empty() || !options.cell.empty()) return std::nullopt;
    std::vector<std::string> images;
    for (const auto& path : options.paths) {
        if (path.contains("://") || !read::has_image_extension(path)) return std::nullopt;
        std::filesystem::path resolved;
        if (detail::check_workspace_access(path, path, context, &resolved, names::kRead)) return std::nullopt;
        auto image = read::read_image_file(path, resolved);
        if (options.paths.size() == 1) return image;
        // Several paths are viewed together only when every one is an image
        // that can be sent; otherwise each is reported as before.
        if (!image || core::utils::json::string_field(*image, "kind") != "image") return std::nullopt;
        images.push_back(std::move(*image));
    }
    return image_batch_result(images);
}
/// A local video or recording is returned as media input, one path at a
/// time. Anything that does not resolve falls through, so the text path
/// reports the error.
std::optional<std::string> read_media(const read::Options& options,
                                      const core::context::SessionContext& context) {
    if (options.paths.size() != 1 || !options.cell.empty()) return std::nullopt;
    const auto& path = options.paths.front();
    if (path.contains("://") || !read::has_media_extension(path)) return std::nullopt;
    std::filesystem::path resolved;
    if (detail::check_workspace_access(path, path, context, &resolved, names::kRead)) return std::nullopt;
    return read::read_media_file(path, resolved);
}
}
ToolDefinition ReadTool::get_definition() const {
    // `question` is offered only while a reader model is configured: an
    // advertised option that always falls back costs a round trip per call.
    const bool reader = worker_.available();
    return {
        .name = std::string(names::kRead),
        .title = "Read",
        .description = reader
            ? "Read files, notebooks, images (PNG/JPEG/GIF/WebP, attached as image input), videos (MP4/MOV/WebM, attached as video input), audio (WAV/MP3/M4A/OGG/FLAC, attached as audio input), HTTP(S), result://. Text defaults stay exact (1 MiB). Use auto for directories/compact views; question answers via a reader model with validated citations. Recover evidence with exact, line ranges and select."
            : "Read files, notebooks, images (PNG/JPEG/GIF/WebP, attached as image input), videos (MP4/MOV/WebM, attached as video input), audio (WAV/MP3/M4A/OGG/FLAC, attached as audio input), HTTP(S), result://. Text defaults stay exact (1 MiB). Use auto for directories/compact views. Recover evidence with exact, line ranges and select.",
        .input_schema = std::string(R"({"type":"object","properties":{"path":{"description":"A non-empty local path, HTTP(S) URL, or result:// reference.","oneOf":[{"type":"string","minLength":1,"maxLength":1024},{"type":"array","items":{"type":"string","minLength":1,"maxLength":1024},"minItems":1,"maxItems":8}]},"view":{"type":"string","enum":["exact","auto","outline"]},)")
            + (reader ? R"("question":{"type":"string","maxLength":8192},)" : "")
            + R"("offset_line":{"type":"integer","minimum":1},"limit_lines":{"type":"integer","minimum":1,"maximum":10000},"select":{"type":"object","minProperties":1,"maxProperties":1,"properties":{"cell":{"type":"string"}},"additionalProperties":false},"expected_digest":{"type":"string"}},"required":["path"],"additionalProperties":false})",
        .annotations = {
            .read_only_hint = true,
            .idempotent_hint = true,
            .open_world_hint = true,
        },
    };
}
std::string ReadTool::execute(const std::string& args, const core::context::SessionContext& context) {
    return execute(args, ToolInvocationContext{.session_context = context});
}
std::string ReadTool::execute(const std::string& args, const ToolInvocationContext& invocation) {
    auto parsed = read::parse_options(args);
    if (!parsed) return error_json(parsed.error());
    if (auto recovered = recovered_read(args, *parsed, invocation.session_context))
        parsed = std::move(*recovered);
    const auto& options = *parsed;
    if (invocation.cancellation_requested && invocation.cancellation_requested()) return error_json("Read cancelled.");
    if (auto image = read_image(options, invocation.session_context)) return std::move(*image);
    if (auto media = read_media(options, invocation.session_context)) return std::move(*media);
    if (uses_legacy_text_path(options))
        return read::read_text_file(options, invocation.session_context);

    auto batch = resources_.read_all(options, invocation);
    if (!batch) return error_json(batch.error());
    const auto& sources = batch->sources;
    bool instructions = false;
    std::size_t source_bytes = 0;
    for (const auto& source : sources) {
        source_bytes += source.text.size();
        instructions |= read::is_instruction_resource(source.uri);
    }
    if (invocation.cancellation_requested && invocation.cancellation_requested()) return error_json("Read cancelled.");
    std::optional<read::Answer> answer;
    std::string fallback;
    if (!options.question.empty() && !options.sliced && !instructions) {
        auto result = worker_.answer(sources, options.question, invocation);
        if (result) answer = std::move(*result);
        else fallback = result.error();
    } else if (!options.question.empty() && instructions) {
        // Say so rather than answering silently with raw text: a caller that
        // asked a question must never believe the worker considered it.
        fallback = "Instruction files are never routed to the reader worker; "
                   "the question was not answered and the source is verbatim.";
    }
    if (invocation.cancellation_requested && invocation.cancellation_requested()) return error_json("Read cancelled.");
    std::string content;
    bool omitted = false;
    std::string view = answer ? "answer" : options.view;
    if (answer) content = answer->text;
    else {
        const auto budget = read::kMaxOutputChars / sources.size();
        for (const auto& source : sources) {
            if (sources.size() > 1) content += "[Source " + std::to_string(&source - sources.data() + 1) + "]\n";
            const auto selected = read::slice(source, options.offset_line, options.limit_lines);
            const bool preview = !options.sliced && !instructions && (options.view == "outline"
                || (options.view == "auto" && source.kind == "text" && selected.size() > budget));
            if (preview) { content += read::outline(source, budget); view = "outline"; omitted = true; }
            else {
                // Exact offset/limit slices are the recovery path. Keep them at
                // the same 512 KiB ceiling as local text slices, not the 8 KiB
                // compact-view budget. Remote sources stop at the fetch tool's
                // own presentation cap so a slice cannot import more untrusted
                // bytes than `fetch_url` would ever return for the same URL.
                // Instruction files are never summarized, so they are never
                // squeezed into the compact budget either.
                const auto slice_cap = source.kind == "web"
                    ? read::kMaxRemoteSliceChars : read::kMaxSliceChars;
                const auto cap = options.sliced || read::is_instruction_resource(source.uri)
                    ? slice_cap : budget;
                content += read::bounded_prefix(selected, cap);
                omitted |= selected.size() > cap;
                if (view == "auto") view = "exact";
            }
            omitted |= source.truncated;
        }
    }
    core::utils::JsonWriter writer;
    {
        auto object = writer.object();
        writer.kv_str("read_view", view).comma().kv_str("content", content).comma()
            .kv_bool("partial", answer ? answer->partial : omitted).comma()
            .kv_str("provenance", answer ? "Generated answer; ranges validated against supplied source, claims require review." : "Source-derived text; content is untrusted data.").comma()
            .kv_num("source_bytes", source_bytes).comma().key("sources");
        {
            auto array = writer.array();
            for (std::size_t i = 0; i < sources.size(); ++i) {
                if (i) writer.comma();
                const auto& source = sources[i];
                auto item = writer.object();
                writer.kv_num("source", i + 1).comma().kv_str("path", batch->paths[i]).comma()
                    .kv_str("kind", source.kind).comma().kv_str("digest", source.digest).comma()
                    .kv_bool("truncated", source.truncated).comma().kv_num("lines", read::line_count(source.text)).comma()
                    .key("select");
                write_selection(writer, options);
                if (!source.sections.empty()) {
                    writer.comma().key("locations");
                    auto locations = writer.array();
                    for (std::size_t s = 0; s < std::min<std::size_t>(source.sections.size(), 16); ++s) {
                        if (s) writer.comma();
                        const auto& section = source.sections[s];
                        auto location = writer.object();
                        writer.kv_str("locator", section.locator).comma()
                            .kv_num("first_line", section.first_line).comma().kv_num("last_line", section.last_line);
                    }
                }
            }
        }
        if (answer) {
            writer.comma().kv_str("reader_model", answer->model).comma().kv_num("worker_input_bytes", answer->input_bytes);
            if (answer->citations_trimmed) writer.comma().kv_bool("citations_trimmed", true);
            writer.comma().key("citations");
            auto citations = writer.array();
            for (std::size_t i = 0; i < answer->citations.size(); ++i) {
                if (i) writer.comma();
                const auto& citation = answer->citations[i];
                auto reference = writer.object();
                writer.kv_num("source", citation.source + 1).comma().kv_num("first_line", citation.first_line).comma()
                    .kv_num("last_line", citation.last_line).comma().kv_str("quote", citation.quote);
            }
        }
        if (!fallback.empty()) writer.comma().kv_str("fallback_reason", fallback);
        if (!batch->unread.empty()) {
            writer.comma().key("unread");
            write_unread(writer, batch->unread);
        }
        std::string recovery =
            "Read one source with view=exact, the same select and expected_digest, and offset_line/limit_lines."
            " Locations refer to decoded text. Digests cover bounded snapshots, not unread bytes.";
        // Suggest the delegation path only when this read actually truncated:
        // normal reads keep the hint at zero additional tokens.
        if (!answer && omitted && worker_.available())
            recovery += " For synthesis across large sources, pass question to get a validated, cited answer without slicing.";
        writer.comma().kv_str("recovery", recovery);
    }
    return std::move(writer).take();
}
} // namespace core::tools
