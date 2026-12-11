#pragma once

#include "Tool.hpp"
#include "core/fork/ForkHost.hpp"

#include <memory>
#include <mutex>
#include <string>

namespace core::tools {

/// `fork`: lets the model fork its own conversation into a thread that works
/// in the background, and hear back from it.
///
/// The tool reads and checks the model's arguments and renders what the host
/// did; the host (core::fork::ForkHost) owns threads and sessions. Filo-only:
/// never offered to MCP clients, and only a host with threads installs one.
class ForkTool final : public Tool {
public:
    [[nodiscard]] ToolDefinition get_definition() const override;
    [[nodiscard]] std::string execute(const std::string& json_args,
                                      const core::context::SessionContext& context) override;
    [[nodiscard]] std::string execute(const std::string& json_args,
                                      const ToolInvocationContext& invocation) override;

    /// Installs the host; without one every call fails.
    void set_host(std::shared_ptr<core::fork::ForkHost> host);

private:
    [[nodiscard]] std::string run(const std::string& json_args,
                                  std::string_view session_id,
                                  const std::function<bool()>& cancelled);

    std::mutex mutex_;
    std::shared_ptr<core::fork::ForkHost> host_;
};

} // namespace core::tools
