#pragma once

#include "gpu/NamedAttributeRef.h"
#include "gpu/SlotOffset.h"

GPU_CONSTANT uint32_t OpNeedsPosition = 1u << 0;
GPU_CONSTANT uint32_t OpNeedsNormal = 1u << 1;
GPU_CONSTANT uint32_t OpNeedsTangent = 1u << 2;
GPU_CONSTANT uint32_t OpNeedsDerivatives = 1u << 3;
GPU_CONSTANT uint32_t OpNeedsColor = 1u << 4;
GPU_CONSTANT uint32_t OpNeedsIndex = 1u << 5;
GPU_CONSTANT uint32_t OpNeedsImages = 1u << 6;
GPU_CONSTANT uint32_t OpNeedsNeighbors = 1u << 7;
GPU_CONSTANT uint32_t OpNeedsView = 1u << 8;
GPU_CONSTANT uint32_t OpNeedsWorld = 1u << 9;
GPU_CONSTANT uint32_t OpNeedsTime = 1u << 10;

// The element drivers use a fixed temporary. Surface programs write directly into their hit.
GPU_CONSTANT uint32_t OpMaxOutputs = 10u;
GPU_CONSTANT uint32_t OpMaxGrids = 16u; // Grids that one voxel program reads
GPU_CONSTANT uint32_t OpMaxOutputWords = 32u;

// Read attributes on the element, a corner's vertex or face, or a weighted point's corners or vertices.
enum class OpElement : uint32_t {
    Own,
    Vertex,
    Face,
    Corners,
    Vertices,
    Placement,
    Constant,
    SurfaceGrid, // A finite scalar or categorical field at the hit's root coordinates
};
struct OpAttributeRef {
    NamedAttributeRef Values DEFAULT();
    OpElement Element DEFAULT();
};
// Columns of a mesh's row of attribute references: colors, opacities, tangents, then texture coordinates by index and names programs read.
GPU_CONSTANT uint32_t ColorColumn = 0u, OpacityColumn = 1u, TangentColumn = 2u, FirstUvColumn = 3u;
struct OpProgramRef {
    uint32_t Index DEFAULT(InvalidOffset), Needs DEFAULT();
    SlotOffset Values DEFAULT(), Attributes DEFAULT(), Images DEFAULT();
};
#ifndef __METAL_VERSION__
// A Metal texture ID, the address of a UDIM table, or zero for a missing image.
struct OpImageTexture {
    uint64_t Texture{};
};
#else
struct Affine;
struct OpImageTexture; // Defined by the source that samples images

// A mesh domain point uses Elements[0].
// Weight the three triangle corners in Elements and their Vertices for texels and surface points.
// Texel neighbors correspond to the next texel along each axis.
struct OpPoint {
    float3 Position, Normal;
    float4 Tangent; // xyz and handedness
    float2 Texcoord; // The texel center's coordinates with V up in a grid or inside a baked triangle
    NamedAttributeRef Baked; // The attribute whose value Texcoord replaces, or no slot
    float4 Color;
    int Index; // Element ordinal for geometry programs or placement point handle at a surface hit
    float Frame, Time;
    uint Elements[3];
    float Weights[3], WeightsDx[3], WeightsDy[3]; // Surface points hold weight derivatives per pixel or ray footprint
    uint Vertex, Face; // A corner's vertex and face, and InvalidOffset for a wire corner's face
    device const uchar *device const *Buffers;
    // The program's named attributes in its order, or for a surface program the mesh's row, which Columns indexes in program order.
    // An absent attribute has no values slot.
    device const OpAttributeRef *Attributes;
    device const uint *Columns;
    uint Vertices[3];
    device const OpImageTexture *Images;
    device const Affine *World; // Instance transform for surface programs
    thread const OpPoint *Neighbors;
    device uint *SurfaceOutput;
    float3 ViewDirection;
    thread const uint4 *Grids; // The words of a voxel program's named values in its order, and then of the number as an integer
    uint GridMask; // A bit for each of them that the volume has
};
#endif
