#pragma once

#include "gpu/Types.h"

// Each byte combines a local vertex index with MeshletGeometryEncoding flags.
using MeshletTriangle = GpuArray<uint8_t, 3>;

struct MeshletPayloadBases {
    uint32_t TriangleIds DEFAULT(), VertexCorners DEFAULT(), LocalTriangles DEFAULT();
};

struct MeshletPayloadSlots {
    uint32_t TriangleIds DEFAULT(InvalidSlot), VertexCorners DEFAULT(InvalidSlot), LocalTriangles DEFAULT(InvalidSlot);
};

struct SurfaceLooseShading {
    vec3 Normal;
    vec4 Color;
};

struct SurfaceStreams {
    uint32_t Meshlets, Nodes, Corners, LocalTriangles;
    uint32_t LooseShading DEFAULT(InvalidSlot), FirstLoose DEFAULT();
};
