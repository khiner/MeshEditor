#include "action/Errors.h"
#include "state/Registry.h"

#include <algorithm>

namespace action {
void Fail(state::Registry &r, std::string message, bool unsupported_extensions) {
    auto &errors = r.Resources.get<Errors>();
    errors.OnlyUnsupportedExtensions = unsupported_extensions && (errors.Messages.empty() || errors.OnlyUnsupportedExtensions);
    errors.Messages.push_back(std::move(message));
}
void FailDocument(state::Registry &r, std::string message) {
    auto &errors = r.Resources.get<Errors>();
    errors.DocumentFailures.push_back(uint32_t(errors.Messages.size()));
    Fail(r, std::move(message));
}
void Warn(state::Registry &r, std::string message) { r.Resources.get<Errors>().Warnings.push_back(std::move(message)); }
void AppendReports(state::Registry &r) {
    auto errors = std::exchange(r.Resources.get<Errors>(), {});
    auto &reports = r.Resources.get<Reports>();
    const auto append = [&](Severity severity, std::string &text) {
        if (Report report{severity, std::move(text)}; reports.Read == reports.Log.size() || reports.Log.back() != report) reports.Log.push_back(std::move(report));
    };
    for (auto &warning : errors.Warnings) append(Severity::Warning, warning);
    for (uint32_t i = 0; i < errors.Messages.size(); ++i) {
        append(std::ranges::contains(errors.DocumentFailures, i) ? Severity::DocumentError : Severity::Error, errors.Messages[i]);
    }
}
} // namespace action
