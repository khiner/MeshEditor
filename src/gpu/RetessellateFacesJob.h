#pragma once
#include "gpu/ElementTables.h"
#include "gpu/ElementWork.h"
#include "gpu/NamedAttributeRef.h"

// Sparse face handles index reusable polygon scratch offsets.
// Dense jobs write the first-triangle table and triangulate faces up to PolygonThreadCorners, leaving larger faces for sparse jobs.
// A job runs one thread per face.
struct RetessellateFacesJob {
    ElementTables Tables DEFAULT();
    SlotOffset Faces DEFAULT(), Scratch DEFAULT();
    ElementWork ChangedTriangles DEFAULT(), ChangedVertices DEFAULT();
    NamedAttributeRef Tangents DEFAULT();
    uint32_t Count DEFAULT();
    uint32_t VertexSlot DEFAULT(), CornerSlot DEFAULT(), FaceRangesSlot DEFAULT(), FaceTrianglesSlot DEFAULT(), TriangleSlot DEFAULT();
};
