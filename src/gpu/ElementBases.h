#pragma once

#include "gpu/Types.h"

// Add a record-relative handle to its domain's base to index the domain's arrays.
struct ElementBases {
    uint32_t Vertices DEFAULT(), Halfedges DEFAULT(), Edges DEFAULT(), Faces DEFAULT(), Triangles DEFAULT();
};
