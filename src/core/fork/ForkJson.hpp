#pragma once

#include "ForkTypes.hpp"

#include <simdjson.h>

#include <string>

namespace core::fork {

/// Appends @p lineage as a JSON object. Empty parts are left out, so a
/// session that never forked writes nothing (see SessionStore).
void append_lineage_json(std::string& out, const Lineage& lineage);

/// Reads an object written by append_lineage_json. Entries without an id are
/// skipped, and unknown outcomes read as `blocked`: a fork whose report
/// cannot be understood must not let its group's follow-up run.
[[nodiscard]] Lineage parse_lineage_json(simdjson::dom::object object);

} // namespace core::fork
