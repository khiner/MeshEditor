#pragma once

struct ImVec2;
namespace state {
struct Registry;
} // namespace state

namespace ui {
// Show the newest unread report above and right of lower_left within extent and return whether the pointer is over its line.
// Click to open the session report list.
bool DrawReportLine(state::Registry &, ImVec2 lower_left, ImVec2 extent);
void DrawDocumentErrors(state::Registry &);
} // namespace ui
