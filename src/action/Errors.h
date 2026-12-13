#pragma once

#include "action/ActionSchema.h"

#include <cstdint>
#include <string>
#include <vector>

namespace state {
struct Registry;
} // namespace state
namespace action {
struct Errors {
    std::vector<std::string> Messages;
    bool OnlyUnsupportedExtensions{false};
    std::vector<uint32_t> DocumentFailures; // Message indices for document failures on disk or in memory
    std::vector<std::string> Warnings;
};

enum class Severity : uint8_t {
    Warning,
    Error,
    DocumentError,
};
struct Report {
    action::Severity Severity;
    std::string Text;
    bool operator==(const Report &) const = default;
};
// List reports in chronological order.
struct Reports {
    std::vector<Report> Log;
    size_t Read{0}; // First unread report
};

// Fail without modifying the document.
void Fail(state::Registry &, std::string, bool unsupported_extensions = false);
// Report an operation that left the document on disk or in memory in an unexpected state.
void FailDocument(state::Registry &, std::string);
void Warn(state::Registry &, std::string);
// Flush warnings before failures and suppress consecutive duplicates until read.
void AppendReports(state::Registry &);
} // namespace action
