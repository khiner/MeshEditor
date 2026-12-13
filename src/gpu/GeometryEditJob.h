#pragma once

#include "gpu/ConnectivityRef.h"
#include "gpu/ElementWork.h"
#include "gpu/GeometryEditMode.h"
#include "gpu/MeshElementSet.h"

// The pass parameter selects the phase.
// Candidates lists edited vertices, Faces and Normals list affected faces and vertices, and MeshletAddresses lists touched clusters.
struct GeometryEditJob {
    ElementWork Candidates DEFAULT();
    ElementWork ChangedVertices DEFAULT();
    ElementWork Faces DEFAULT();
    ElementWork Normals DEFAULT();
    ElementWork MeshletAddresses DEFAULT();
    ConnectivityRef Connectivity DEFAULT();
    uint32_t FaceTriangleStartSlot DEFAULT();
    SlotOffset ElementMeshlets[3] DEFAULT(); // Meshlet handles by element
    SetArenaSlots MeshletSets DEFAULT();
    uint32_t MeshletSet DEFAULT(InvalidOffset);
    GeometryEditMode Mode DEFAULT();
};
