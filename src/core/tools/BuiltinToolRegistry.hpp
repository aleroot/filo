#pragma once

#include "AskUserQuestionTool.hpp"
#include "ForkTool.hpp"
#include "OpenDocumentTool.hpp"
#include "../memory/MemoryStore.hpp"

#include <filesystem>
#include <functional>
#include <memory>
#include <optional>
#include <vector>

namespace core::tools {

class ToolManager;

struct BuiltinToolRegistrationOptions {
    bool include_get_time = false;
    bool include_conversation = false;
    bool include_workspace_config = false;
    bool include_delegate_task = false;
    bool include_ask_user_question = false;
    /// Web search runs through the active LLM provider's native backend.
    /// Hosts without an active provider (the MCP server) cannot serve it, so
    /// they must not advertise it.
    bool include_web_search = false;
    bool include_python = false;
    bool include_instruction_skills = true;
    bool discover_python_skills = false;

    std::function<void(QuestionRequest)> ask_user_question_callback = {};
    std::shared_ptr<AskUserQuestionTool>* ask_user_question_tool_out = nullptr;
    /// Registers open_document and hands it back here, so the host can
    /// install its pane. Only an interactive host with a document pane sets
    /// it; the tool is agent_only, so it never reaches MCP clients either way.
    std::shared_ptr<OpenDocumentTool>* open_document_tool_out = nullptr;
    /// Registers fork and hands it back here, so the host can install the
    /// threads it forks into. Only a host that runs threads sets it.
    std::shared_ptr<ForkTool>* fork_tool_out = nullptr;
    /// Semantic store from the execution-root MemorySystem. When unset the
    /// tool uses the process's store (same file, separate owner). An off
    /// store (--memory=off) registers no memory tool.
    std::optional<core::memory::MemoryStore> memory_store = {};
    /// Root that `read` resolves `result://` references against. It must match
    /// the root the owning Agent stores oversized tool output in; when unset
    /// both sides use ToolResultStore's default root.
    std::optional<std::filesystem::path> tool_result_root = {};
    /// Workspace roots skill discovery scans, in precedence order
    /// (core::workspace::ordered_roots(): index 0 is the primary, the rest are
    /// additional roots). When empty, discovery falls back to the process-wide
    /// Workspace singleton — the roots the composition root built from the `-w`
    /// flags — and never to the ambient working directory.
    std::vector<std::filesystem::path> workspace_roots = {};
};

[[nodiscard]] BuiltinToolRegistrationOptions agent_builtin_tool_options();
[[nodiscard]] BuiltinToolRegistrationOptions mcp_builtin_tool_options();

void register_builtin_tools(ToolManager& tool_manager,
                            BuiltinToolRegistrationOptions options);

} // namespace core::tools
