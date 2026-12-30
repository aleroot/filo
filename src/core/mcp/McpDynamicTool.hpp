#pragma once

#include "../tools/Tool.hpp"
#include "../utils/JsonText.hpp"
#include "McpClientSession.hpp"
#include <chrono>
#include <exception>
#include <memory>
#include <string>
#include <stdexcept>

namespace core::mcp {

// ---------------------------------------------------------------------------
// McpDynamicTool — adapts one tool from an external MCP server into filo's
// Tool interface.  The underlying session is shared among all tools exposed
// by the same server.
// ---------------------------------------------------------------------------
class McpDynamicTool : public core::tools::Tool {
public:
    McpDynamicTool(std::shared_ptr<IMcpClientSession> session, const McpToolDef& tool_def, std::string server_name,
                   std::shared_ptr<McpServerActivity> activity = nullptr)
        : session_(std::move(session))
        , server_name_(std::move(server_name))
        , activity_(std::move(activity)) {
        // Build ToolDefinition from the McpToolDef
        def_.name        = tool_def.name;
        def_.title       = tool_def.title.empty() ? tool_def.name : tool_def.title;
        def_.description = "[MCP:" + server_name_ + "] " + tool_def.description;
        def_.input_schema = tool_def.input_schema;
        def_.output_schema = tool_def.output_schema;
        def_.annotations = tool_def.annotations;
        // A remote MCP server authorizes its own destination; a local stdio
        // server runs a process tree Filo does not confine, so it cannot be
        // constrained and must not pretend otherwise.
        def_.network_mediation =
            (session_ && session_->network_endpoint())
                ? core::tools::NetworkMediation::mediated
                : core::tools::NetworkMediation::unmediated;
        for (const auto& p : tool_def.parameters) {
            def_.parameters.push_back({
                .name        = p.name,
                .type        = p.type.empty() ? "string" : p.type,
                .description = p.description,
                .required    = p.required,
                .schema      = p.schema,
                .items_schema = p.items_schema,
            });
        }
    }

    core::tools::ToolDefinition get_definition() const override { return def_; }

    std::string execute(
        const std::string& json_args,
        const core::context::SessionContext& /*context*/) override {
        if (!activity_) return call(json_args);
        const auto started = std::chrono::steady_clock::now();
        activity_->begin(def_.name);
        std::string result = call(json_args);
        // call() folds both transport failures and isError results into an
        // {"error":"..."} envelope, so its prefix is the failure signal.
        constexpr std::string_view kErrorPrefix = R"({"error":")";
        const bool failed = result.starts_with(kErrorPrefix);
        std::string_view error;
        if (failed) {
            error = std::string_view(result).substr(kErrorPrefix.size());
            if (error.ends_with("\"}")) error.remove_suffix(2);
        }
        activity_->finish(
            def_.name, failed, error,
            std::chrono::duration_cast<std::chrono::milliseconds>(
                std::chrono::steady_clock::now() - started));
        return result;
    }

private:
    std::string call(const std::string& json_args) {
        try {
            return session_->call_tool(def_.name, json_args);
        } catch (const std::exception& e) {
            return std::string(R"({"error":"MCP tool call failed: "})").insert(
                22, core::utils::escape_json_string(e.what()));
        }
    }

    std::shared_ptr<IMcpClientSession>   session_;
    core::tools::ToolDefinition        def_;
    std::string                          server_name_;
    std::shared_ptr<McpServerActivity>   activity_;
};

} // namespace core::mcp
