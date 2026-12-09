#pragma once

#include "InlineCommands.hpp"
#include "../memory/MemoryPolicy.hpp"

namespace core::commands {

/// `/memory` written anywhere in a prompt (`fix the parser /memory pause`).
/// Only the switches qualify: `add`, `forget` and `clear` take text or destroy
/// memories, so prose must never be able to trigger them. @p policy is this
/// session's, read without touching the store, so the catalog can be rebuilt
/// while the user types.
///
/// Defined beside the `/memory` command (CommandExecutor.cpp), which parses
/// these values, so the two cannot drift apart.
[[nodiscard]] InlineCommandSpec memory_inline_command(
    const core::memory::MemoryThreadPolicy& policy);

} // namespace core::commands
