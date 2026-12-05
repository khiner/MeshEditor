#pragma once

struct ImVec2;
namespace state {
struct Registry;
} // namespace state

namespace ui {
// Draws the newest unread report as one line above and right of `lower_left`, and the list of the session's reports that clicking it opens, each within `extent`.
// Returns whether the mouse is over the line.
bool DrawReportLine(state::Registry &, ImVec2 lower_left, ImVec2 extent);
// Draws a modal popup of the unread document errors.
void DrawDocumentErrors(state::Registry &);
} // namespace ui
