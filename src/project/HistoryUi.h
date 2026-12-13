#pragma once

#include "Panel.h"

namespace project {
struct Project;
void HandleHistoryShortcuts(Project &);
bool DrawHistoryPanel(Project &, HistoryPanel &, bool interactive);
} // namespace project
