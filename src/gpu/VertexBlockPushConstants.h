#pragma once

#include "gpu/MeshRecord.h"

struct SurfaceIndicatorJob {
    MeshRecord Mesh;
    uint32_t Handles, Faces, Output, First;
};

// Each canonical vertex block spans this many threadgroups, one lane per element slot.
GPU_CONSTANT uint32_t VertexBlockGroups = 4u;

struct VertexBlockPushConstants {
    uint32_t FirstBlock DEFAULT(); // This dispatch's first block of the mesh
    uint32_t Instance DEFAULT();
    uint32_t LiveSlot DEFAULT(InvalidSlot);
    // One bound per block of the mesh, posed boxes or static selection aggregates.
    SlotOffset Boxes DEFAULT(), Leaves DEFAULT();
    // Excite mode draws only the selected vertices and picks them by their unoffset ids.
    uint32_t SoundPoints DEFAULT();
    // Use InvalidSlot to skip depth pyramid culling.
    uint32_t PyramidSamplerSlot DEFAULT(InvalidSlot);
    // Cull blocks below this projected diameter in pixels.
    float MinDiameterPixels DEFAULT();
    // Exact viewport surfaces retain indicator segments without keeping uniform connectivity.
    SlotOffset Indicators DEFAULT();
    uint32_t IndicatorCount DEFAULT(), FaceIndicators DEFAULT();
};
