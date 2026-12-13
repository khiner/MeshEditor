#pragma once

#include "gpu/SlotOffset.h"

// Resolve record-relative handles to arena addresses through each domain's table.
struct ElementTables {
    SlotOffset Vertices DEFAULT(), Halfedges DEFAULT(), Edges DEFAULT(), Faces DEFAULT(), Triangles DEFAULT();
};
