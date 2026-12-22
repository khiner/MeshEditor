#pragma once
#include "gpu/ConnectivityRef.h"
#include "gpu/ElementWork.h"

// Group faces into charts whose normals stay within an angle of the chart's normal, project each chart along its normal and pack the charts.
// Per-face runs are indexed by face handle and per-halfedge runs by halfedge handle.
struct UnwrapJob {
    ConnectivityRef Connectivity DEFAULT();
    DomainBlocks Blocks DEFAULT(), HalfedgeBlocks DEFAULT();
    uint32_t VertexSlot DEFAULT(InvalidSlot);
    float Limit DEFAULT(); // Cosine of the widest face-to-chart normal angle
    uint32_t Round DEFAULT();
    // Word offsets into the job's scratch
    uint32_t Neighbors DEFAULT(); // Per halfedge: face across its edge, or InvalidOffset
    uint32_t Normals DEFAULT(); // Per face: packed_float3 area-scaled normal
    uint32_t Labels DEFAULT(); // Per face: the face storing its chart's record
    uint32_t Charts DEFAULT(); // Per face: UnwrapChart
    uint32_t Picks DEFAULT(); // Per face: greatest neighbor key, then the least chart with it
    uint32_t Shares DEFAULT(); // Fixed-point scale of sent weight over the taker's weight
    uint32_t Changed DEFAULT(); // One word: another round is needed or a chart overlaps itself
    uint32_t Ordinals DEFAULT(); // Per face and one more: chart ordinals
    uint32_t Bounds DEFAULT(); // Per chart ordinal and turn: ordered greatest -u, -v, u, v
    uint32_t Placements DEFAULT(); // Per chart ordinal: packed_float4 scaled cosine, sine, then origin uv
    uint32_t Uvs DEFAULT(); // Per halfedge: packed_float2
    uint32_t RasterOf DEFAULT(); // Per chart ordinal: rastered chart index, or InvalidOffset
    uint32_t Rasters DEFAULT(); // Per variant and rastered chart: UnwrapRaster
    uint32_t Masks DEFAULT(), Grown DEFAULT(); // One bit per cell in rows of whole words, and the same dilated by Border cells
    uint32_t Occupancy DEFAULT(); // Per variant: rows of placed charts' dilated cells
    uint32_t Tops DEFAULT(); // Per variant: rows in use, or InvalidOffset when a chart has no place
    uint32_t Border DEFAULT(), RasterCount DEFAULT();
    uint32_t Raster DEFAULT(), Rows DEFAULT(); // The chart a pass places, and its greatest height across variants
    float Tolerance DEFAULT(); // Greatest penetration depth not counted as overlap
    // Box tree over faces sorted by Morton cell: node n has children 2n and 2n + 1, and leaves start at node Leaves.
    uint32_t Cells DEFAULT(); // Per cell and one more: face count, then first sorted index, then end
    uint32_t Sorted DEFAULT(); // Faces in cell order
    uint32_t Boxes DEFAULT(); // Per node: four floats (min, -max), infinite over no face
    uint32_t Checked DEFAULT(); // Per face: its chart has no overlap
    uint32_t CellBits DEFAULT(), Leaves DEFAULT(), Level DEFAULT(); // Bits per cell coordinate, a power of two, level a refit pass reads
    uint32_t Crossed DEFAULT(); // Per chart ordinal: set when it overlaps itself
    uint32_t Cuts DEFAULT(); // Self-overlapping charts are cut into single faces after UnwrapMostCuts
    // Per face: whether the face leaves its chart, then after a cut its previous chart << 1 | left
    uint32_t Parts DEFAULT();
};

struct UnwrapChart {
    vec3 Sum; // Area-scaled normals
    uint32_t Spread; // Ordered bits of the least face-to-chart normal cosine
    uint32_t Best, Choice; // Greatest joinable neighbor key and the least neighbor with it
    // From charts sent to it: weight in shares of its own, ordered bits of their faces' least cosine, and sum in units of its weight / UnwrapSumParts
    uint32_t Sent, Widest;
    GpuArray<int32_t, 3> Added;
};
struct UnwrapRaster {
    uint32_t Mask; // Word offset of its cells
    uint32_t Width, Height; // Cells including the border
    uint32_t Place; // Top row << 16 | left column
    vec2 Origin; // Least corner in the box packing's texture coordinates
    float Scale; // Cells per unit of those coordinates
};
GPU_CONSTANT uint32_t UnwrapSumParts = 1u << 22u;
// A cut removes one layer, so only adversarial surfaces reach the limit.
GPU_CONSTANT uint32_t UnwrapMostCuts = 12u;
// Bound rotations, evenly spaced over a quarter turn
GPU_CONSTANT uint32_t UnwrapTurns = 4u;
// Grid cells per side, words per strip row, parallel scales
GPU_CONSTANT uint32_t UnwrapGridCells = 256u, UnwrapStripWords = UnwrapGridCells / 32u, UnwrapVariants = 24u;
