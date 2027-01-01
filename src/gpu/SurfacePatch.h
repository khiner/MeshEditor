#pragma once

#include "gpu/SlotOffset.h"

// Regular patches use a row-major cubic B-spline net and a boundary mask.
// Residuals use four limit points followed by the two tangent controls at each point.
// The last four entries store a support range and links for a shared field bound.
// Geometry uses Boundary and LimitCorners for the support range or a shared ring.
struct SurfacePatch {
    GpuArray<uint32_t, 16> Controls DEFAULT();
    uint32_t Face DEFAULT(), Boundary DEFAULT(), LimitCorners DEFAULT();
};

struct SurfaceDomain {
    // Isolation and tessellation share the address. Only a transition midpoint
    // needs a reserved bit. SurfaceCount checks the spacing of each actual cut.
    static GPU_CONSTANT uint32_t Bits = 30, Isolation = Bits - 1;
    uint32_t Root, X, Y, Span;
};
// Local axes point along the outgoing and incoming rays of a face corner.
// The positive quadrant plus the adjacent quadrants supply every regular child.
struct SurfaceSector {
    GpuArray<uint32_t, 9> Net;
    uint32_t Next, Prev; // Across the outgoing and incoming edges, or a boundary
    // Invalid A selects a smooth vertex with B sharp edges (one for a dart).
    // Otherwise equal rays pin the corner and distinct rays form a crease.
    uint32_t A, B;
};
struct SurfaceFan {
    uint32_t First, Count, Depth;
};
struct SurfaceFanRun {
    uint32_t First, Steps;
};
struct SurfaceFanJob {
    uint32_t Table, Controls, Base, Fans, Sectors, Runs, Dirty, Start;
    uint32_t Demand DEFAULT(InvalidSlot), First DEFAULT(), FirstSector DEFAULT();
    float Tolerance DEFAULT();
};

struct SurfaceControlJob {
    uint32_t Table, Controls, Source, SourceBase, Components, RowBase, ControlBase, Dirty, Gather;
    uint32_t Count DEFAULT();
};
// The immutable prefix of a cut stays in the cage allocation. The suffix
// starts at logical index Split, with Offset already adjusted by -Split.
struct SurfaceSlice {
    uint32_t Offset, Prefix, Split;
};
inline uint32_t SurfaceIndex(SurfaceSlice s, uint32_t i) {
    return (i < s.Split ? s.Prefix : s.Offset) + i;
}
// Both shading and displacement look up a field using the geometry patch ID.
struct SurfaceFieldRef {
    uint32_t Patches DEFAULT(InvalidSlot), Controls DEFAULT(InvalidSlot);
    SurfaceSlice PatchShift DEFAULT();
    uint32_t ControlShift DEFAULT();
    uint32_t LinearRoots DEFAULT(InvalidOffset), Width DEFAULT(4u);
};
struct SurfaceFieldJob {
    SurfaceFieldRef Field;
    uint32_t Depths, Tiles, Components, FirstPatch, FirstTile, Values, ValueBase;
    float Tolerance;
    uint32_t Normal, Sites, Grids, FirstSite, Support, Placement;
    uint32_t Dirty DEFAULT(InvalidSlot);
    uint32_t Count DEFAULT();
};

struct SurfaceWeight {
    uint32_t Vertex;
    float Weight;
};

// Scalar height from one smooth field, position or filtered image channel.
// The scalar can be scaled and shifted on either side of a sine or cosine.
struct SurfaceHeight {
    vec4 Axis DEFAULT(); // An object-space plane for a position input
    vec2 Inner DEFAULT(), Outer DEFAULT();
    uint32_t Wave DEFAULT(), Component DEFAULT();
    SurfaceFieldRef Field DEFAULT();
    uint32_t Images DEFAULT(InvalidSlot), ImageWord DEFAULT(), Sampling DEFAULT(), Cubic DEFAULT();
    uvec2 Size DEFAULT();
    uint32_t Tiles DEFAULT(InvalidSlot), FirstTile DEFAULT();
};

GPU_CONSTANT uint32_t HeightTileSize = 8u;
struct HeightTile {
    vec2 Range, Slope, Second;
    float Mixed;
};
struct HeightTilePass {
    uint32_t Heights, Index, Input, Output;
    uvec2 Extent;
};

// A face chart owns an immutable grid in parameter space. Each cell keeps four offsets in winding order.
struct SurfaceGrid {
    uint32_t First DEFAULT(), Size DEFAULT();
    float U DEFAULT(), V DEFAULT(), Span DEFAULT(), BreakError DEFAULT();
    // Source holds the scalar for the pose. Owner holds a rejection flag shared
    // only by charts joined through an edge or vertex.
    uint32_t Owner DEFAULT(InvalidOffset), Rejected DEFAULT(), Source DEFAULT(), Changed DEFAULT();
    float Height DEFAULT(), OffsetError DEFAULT();
    uint32_t Function DEFAULT(InvalidOffset);
    float Amplitude DEFAULT(), LinearError DEFAULT();
    uint32_t BreakDepth DEFAULT(InvalidOffset); // No interpolation across a slope jump at or beyond this depth
};
// Charts joined at an edge or vertex must agree on the displacement method.
// Keep the reason for a sampled offset when combining charts or shutter samples.
struct SurfaceMethod {
    static GPU_CONSTANT uint32_t Continuous = 1, Sampled = 2, Failed = 4;
    static GPU_CONSTANT uint32_t Mixed = Continuous | Sampled;
};
template<class Grids> inline uint32_t OffsetMethod(Grids grids, uint32_t patch) {
    const auto owner = grids[patch].Owner;
    if (owner == InvalidOffset) return SurfaceMethod::Sampled;
    return grids[owner].Rejected ? SurfaceMethod::Sampled | SurfaceMethod::Failed : SurfaceMethod::Continuous;
}

struct SurfaceNormalSource {
    uint32_t Live, Instance, Output, First;
    uint32_t Count DEFAULT();
};
struct SurfaceDisplace {
    uint32_t Links, Offsets, FirstSite, Instance, Count, Patterns DEFAULT();
    uint32_t Grids DEFAULT(InvalidSlot), FirstPatch DEFAULT(), Material DEFAULT(InvalidOffset), Sites DEFAULT(InvalidSlot);
};

// Up to four cells per side, one bit per perimeter interval in winding order.
struct SurfaceTile {
    uint32_t Patch, FirstCorner, FirstTriangle;
    uint16_t Size, Splits, U, V, Divisions, LocalBase;
    // Up to 25 regular corners and 16 midpoints. Only the owner writes the shared position.
    GpuArray<uint32_t, 2> Owners DEFAULT();
};

// Wide sectors share a single support box stored after the per-patch envelopes.
// Their Boundary is the box index and LimitCorners is SurfaceRing.
GPU_CONSTANT uint32_t SurfaceRing = 0xffffffffu;
GPU_CONSTANT uint32_t SurfaceRingThreshold = 8;
GPU_CONSTANT float SurfaceProjectionMargin = .8f;
struct SurfaceRingJob {
    uint32_t Table, Rings, Support, Points, ControlBase, Envelopes, FirstRing;
    uint32_t Count DEFAULT();
};
struct SurfaceEnvelope {
    vec3 Min, Max;
    float Error;
    uint32_t Dirty DEFAULT();
};
struct SurfaceEmit {
    uint32_t Points, Patches, Sites, Tiles;
    uint32_t Positions, Normals, Corners, Triangles, LocalTriangles;
    uint32_t FirstPatch, CornerFaces, Support, Envelopes, RayIndices, ControlBase;
    uint32_t FirstEnvelope, FirstRing, FirstSite;
    SurfaceSlice PatchBase;
    SurfaceSlice MotionDomains DEFAULT();
    SlotOffset MotionRoots DEFAULT();
    uint32_t Grids DEFAULT(InvalidSlot), Offsets DEFAULT(InvalidSlot);
    uint32_t FirstTile DEFAULT(), VertexShift DEFAULT(), PatchShift DEFAULT(), Heights DEFAULT(InvalidSlot), Diagonals DEFAULT(InvalidSlot), Dirty DEFAULT(InvalidSlot), Placement DEFAULT(InvalidSlot), Fields DEFAULT(InvalidSlot);
    uint32_t Count DEFAULT();
};

// Endpoints split each shared line into intervals. Owner is the lowest incident
// side and writes its interior. CornerOwner does the same across intersecting lines.
struct SurfaceInterval {
    uint32_t Coordinate, Vertex, Owner DEFAULT(InvalidOffset), CornerOwner DEFAULT(InvalidOffset);
};
struct SurfaceEdge {
    uint32_t Step, First;
};
struct SurfaceSideRun {
    uint32_t Begin, End, Span;
};
struct SurfaceChart {
    GpuArray<SurfaceSideRun, 4> Sides;
    uint32_t EndCap; // Isolation depth of a corner-only patch, zero for a regular span.
};
// A side includes its start corner. The next side owns its end.
inline uvec2 SurfaceBoundary(uint32_t x, uint32_t y, uint32_t size) {
    if (!y && x < size) return {0, x};
    if (x == size && y < size) return {1, y};
    if (y == size && x) return {2, size - x};
    return {3, size - y};
}
// Both the finite lattice and the projected cut walk an oriented dyadic edge.
template<class Edges> inline uint32_t CoordinateAt(Edges edges, SurfaceSideRun r, uint32_t delta) {
    return edges[r.Begin].Coordinate + (r.End > r.Begin ? delta : -delta);
}
template<class Edges> inline uint32_t IntervalAt(Edges edges, SurfaceSideRun r, uint32_t coordinate) {
    uint32_t a = r.Begin < r.End ? r.Begin : r.End, z = r.Begin < r.End ? r.End : r.Begin;
    while (z - a > 1) {
        const uint32_t m = a + (z - a) / 2;
        if (coordinate < edges[m].Coordinate) z = m;
        else a = m;
    }
    return a;
}
struct SurfaceSize {
    uint32_t Vertices, Tiles, Corners, Triangles, Meshlets;
};
struct SurfacePlacement {
    SurfaceSize First;
    uint16_t Divisions, Local;
    uint32_t Vertices, Triangles, Dirty, Primitive, Coarse;
};
GPU_CONSTANT uint32_t SurfaceBlockSize = 32, SurfaceBalanceWidth = 128;
struct SurfaceChange {
    static GPU_CONSTANT uint32_t Geometry = 1, Request = 2, Refine = 4, Topology = 8;
    static GPU_CONSTANT uint32_t Connect = 16, Indices = 32, Place = 64, Failed = 128;
};
struct SurfaceBlock {
    SurfaceSize Size, First;
    uint32_t Reduced, Dirty;
};
GPU_CONSTANT uint32_t MaxSurfaceDepth = 10;
inline uint32_t SurfaceDepth(uint32_t request) {
    return request == InvalidOffset ? 4u : request < MaxSurfaceDepth ? request : MaxSurfaceDepth;
}
struct SurfaceCutJob {
    SurfaceSlice Charts, Intervals;
    uint32_t Placement, Blocks, Requests, Patches, First, Count;
    uint32_t FirstInterval, FirstBlock, Passes, Bias;
    uint32_t Edges, ControlBase, FirstEnvelope;
    SurfaceSlice PatchBase;
    uint32_t Tiles, Corners, Meshlets, FirstVertex, FirstTriangle, FirstTile, Refresh;
    uint32_t Bounds, Support, Controls, Grids, Fields, Clips, FirstClip, ClipCount;
    vec2 HalfExtent;
    float Tolerance, Near, SecondaryScale;
    SlotOffset FacePrimitives, Routes;
    uint32_t IntervalCount, Active, Arguments;
};
