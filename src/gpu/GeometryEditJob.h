#pragma once

#include "gpu/ConnectivityRef.h"
#include "gpu/ElementWork.h"
#include "gpu/GeometryEditMode.h"

// The pass parameter selects the phase.
// Candidates lists edited vertices, Faces and Normals list affected faces and vertices, and Meshlets lists touched clusters.
struct GeometryEditJob {
    ElementWork Candidates DEFAULT();
    ElementWork ChangedVertices DEFAULT();
    ElementWork Faces DEFAULT();
    ElementWork Normals DEFAULT();
    ElementWork Meshlets DEFAULT();
    ConnectivityRef Connectivity DEFAULT();
    uint32_t FaceTriangleStartSlot DEFAULT();
    SlotOffset ElementMeshlets[3] DEFAULT(); // Meshlet handles by element
    GeometryEditMode Mode DEFAULT();
};
