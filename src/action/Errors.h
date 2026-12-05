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
    std::vector<uint32_t> DocumentFailures; // The indices of the messages after which the document on disk or in memory is not what the user expects
    std::vector<std::string> Warnings; // What actions that succeed leave out or change
};

enum class Severity : uint8_t {
    Warning,
    Error,
    DocumentError, // An error after which the document on disk or in memory is not what the user expects
};
struct Report {
    action::Severity Severity;
    std::string Text;
    bool operator==(const Report &) const = default;
};
// The session's reports, oldest first.
struct Reports {
    std::vector<Report> Log;
    size_t Read{0}; // The reports before this index are read.
};

// Fails the running action, which leaves the document as it was.
void Fail(state::Registry &, std::string, bool unsupported_extensions = false);
// Fails an operation after which the document on disk or in memory is not what the user expects.
void FailDocument(state::Registry &, std::string);
// Reports what the running action leaves out or changes, which does not fail it.
void Warn(state::Registry &, std::string);
// Appends the pending warnings, then the pending failures, to the session's reports and clears them.
// A report equal to the newest unread one is left out, so a failure that repeats shows once until it is read.
void AppendReports(state::Registry &);
} // namespace action
