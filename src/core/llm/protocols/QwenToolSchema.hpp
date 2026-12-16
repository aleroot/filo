#pragma once

#include <string>
#include <string_view>

namespace core::llm::protocols {

/// How a Qwen route rewrites a tool's parameter schema on the wire.
struct QwenToolSchemaRelaxation {
    /// Write `additionalProperties:true` on object levels that declare
    /// properties but leave additionalProperties unset. JSON Schema already
    /// reads the omission as open; DashScope's constrained decoder (qwen4-max)
    /// reads it as closed, so the model drops the keys a task needs or repeats
    /// the declared ones. Skipped for a schema that uses unevaluatedProperties.
    bool open_undeclared_objects = false;
};

/// Qwen Code's wire relaxation for OpenAI-compatible tool schemas
/// (schemaConverter.ts relaxSchemaForFunctionCalling, #7315). Gateways that
/// enforce OpenAI's structured-output contract promote every property to
/// required when a level says `additionalProperties:false`, which would force
/// the model to fill every optional argument. It also drops `$schema`, `$id`,
/// `uniqueItems`, empty `properties` maps and length/item limits of 1999 or
/// more. Local validation still enforces the source schema. A schema that is
/// not valid JSON is returned unchanged.
[[nodiscard]] std::string relax_qwen_tool_schema(std::string_view schema,
                                                 QwenToolSchemaRelaxation relaxation = {});

} // namespace core::llm::protocols
