#pragma once
#include "gpu/ConnectivityRef.h"
#include "gpu/Element.h"
#include "gpu/ElementLayers.h"
#include "gpu/ElementWork.h"
#include "gpu/MeshTopologyOp.h"
#include "gpu/MorphTargetVertex.h"
#include "gpu/NamedAttributeRef.h"
#include "gpu/SurfacePose.h"

GPU_CONSTANT uint32_t TopologyCountQuantities = 5u;
GPU_CONSTANT uint32_t NoTopologyOutput = 15u;
GPU_CONSTANT uint32_t NoTopologyOutputs = 0xffffu;

enum class PrimitiveForm : uint32_t { Plane,
                                      Box,
                                      Sphere,
                                      Cylinder,
                                      Capsule };
struct PrimitivePointsJob {
    SlotOffset Table;
    uint32_t Slot, Count;
    PrimitiveForm Form;
    vec3 Size;
    uint32_t Slices, Rows;
    mat3 Rotation;
};

// Populate outputs after the count scan and exact allocation on the host.
// Arena offsets index the arenas the push constants identify by slot.
struct RefinePointsJob {
    SlotOffset Weights, Input, Output, Table, InputTable;
    uint32_t Count;
    ShapeDestination Shape DEFAULT();
};

struct MeshTopologyJob {
    MeshTopologyOp Op DEFAULT();
    uint32_t Flags DEFAULT();
    uint32_t Steps DEFAULT(1); // Extrude region: layers of copies, each moved through the transform once more
    float Param0 DEFAULT();
    float Param1 DEFAULT();
    // Override parameters with optional float attributes indexed by element in the operator's input domain.
    NamedAttributeRef Param0Attribute DEFAULT();
    NamedAttributeRef Param1Attribute DEFAULT();
    uint32_t TargetVertex DEFAULT(InvalidOffset);
    vec3 TargetPosition DEFAULT();
    mat3 CopyRotation DEFAULT();
    vec3 CopyTranslation DEFAULT();
    // A plane as its unit normal and offset, positive on the normal's side.
    vec3 PlaneNormal DEFAULT();
    float PlaneOffset DEFAULT();
    // Specify knife segments in pixels of the target after the mesh-to-clip transform.
    mat4 ScreenTransform DEFAULT();
    vec2 Extent DEFAULT();
    vec2 KnifeStart DEFAULT();
    vec2 KnifeEnd DEFAULT();
    // List level set lattice points in vertex order with grid points before body centers.
    GpuArray<uint32_t, 3> LatticeSize DEFAULT();
    ConnectivityRef SrcConnectivity DEFAULT();
    uint32_t SrcVertexCount DEFAULT();
    uint32_t SrcHalfedgeCount DEFAULT();
    uint32_t SrcFaceCount DEFAULT();
    uint32_t SrcEdgeCount DEFAULT();
    ElementWork SrcVertexWork DEFAULT(), SrcHalfedgeWork DEFAULT(), SrcFaceWork DEFAULT(), SrcEdgeWork DEFAULT();
    // Boolean second-source elements follow first-source elements in each compact domain.
    GpuArray<uint32_t, 4> Src2Counts DEFAULT();
    GpuArray<ElementWork, 4> Src2Elements DEFAULT();
    // SourceLayers stores corner flags in the low 16 bits and vertex flags in the high 16 bits.
    // CornerAttributes and VertexAttributes describe outputs.
    uint32_t SourceLayers DEFAULT();
    ElementLayers SrcLayers DEFAULT(), DstLayers DEFAULT();
    SlotOffset Boolean DEFAULT(); // BooleanJob in scratch storage
    SlotOffset Simplify DEFAULT(); // Decimate collapses edges elected by SimplifyJob.
    Element SelectionElement DEFAULT();
    ElementWork VertexSelection DEFAULT(), EdgeSelection DEFAULT(), FaceSelection DEFAULT();
    uint32_t SelectionOffset DEFAULT();
    ElementWork PrimitiveWork DEFAULT();
    uint32_t SkinGroups DEFAULT();
    uint32_t HasVertexPrimitives DEFAULT(); // Bit 0: source, bit 1: destination
    uint32_t CornerAttributes DEFAULT();
    uint32_t VertexAttributes DEFAULT();
    // A face list: a count, then each face's length and vertex indices.
    uint32_t ListOffset DEFAULT(InvalidOffset);
    uint32_t MorphTargetCount DEFAULT();
    uint32_t CollapseCount DEFAULT();
    SlotOffset CollapseVertices DEFAULT(); // Rank selected handles or all source vertices if absent.
    uint32_t DstCornerOffset DEFAULT();
    ConnectivityRef DstConnectivity DEFAULT();
    uint32_t DstVertexCount DEFAULT();
    uint32_t DstHalfedgeCount DEFAULT();
    uint32_t DstFaceCount DEFAULT();
    // Handles per compact index.
    SlotOffset DstVertexHandles DEFAULT(), DstFaceHandles DEFAULT();
    // Output selection mask words by arena address, or none.
    SlotOffset DstVertexBits DEFAULT();
    SlotOffset DstEdgeBits DEFAULT();
    SlotOffset DstFaceBits DEFAULT();
    uint32_t DstTriangleOffset DEFAULT();
    // Scratch layout, in words.
    uint32_t StateOffset DEFAULT(); // Two words for a border with unselected faces and a label change this round
    uint32_t FlagVertexOffset DEFAULT(); // Per source vertex: tagged, kept, region, and copy bits
    uint32_t VertexTargetOffset DEFAULT(); // Per source vertex: the source vertex its corners map to
    uint32_t FlagHalfedgeOffset DEFAULT(); // Per source halfedge
    uint32_t FlagFaceOffset DEFAULT(); // Per source face: 1 when the face survives
    // TopologyCountQuantities count arrays over source vertices, halfedges, faces, the appended list and a terminator.
    // The arrays count vertices, faces, face corners, wire corners and provenance pairs, in that order.
    // Face corners precede wire corners in the output allocation.
    uint32_t CountsOffset DEFAULT();
    uint32_t CountEntries DEFAULT();
    uint32_t CountBlockOffset DEFAULT();
    uint32_t CountBlockCount DEFAULT();
    // Per output vertex: source a, source b, and the weight of b as float bits.
    // Reused after vertex gathering for polygon tessellation links and projected points.
    uint32_t VertexMapOffset DEFAULT();
    // Per halfedge: two source corners, interpolation weight bits, inherited source halfedge, and selection flag.
    uint32_t CornerMapOffset DEFAULT();
    uint32_t FaceMapOffset DEFAULT(); // Per output face: source face or InvalidOffset
    uint32_t CornerProvenanceOffset DEFAULT(); // Custom normals or tangents only: compact output vertex and face per corner
    // For iterative passes, store each face's label, region boundary halfedge count and minimum index, and loop length.
    // Follow with edge and dissolved edge counts by source vertex.
    uint32_t LabelOffset DEFAULT();
    // Per source halfedge: an edge split's sector representative, or a triangulated face's ear links and values, six words per halfedge.
    // Per source edge: a subdivide's listed cut count or junction vertex, a screen cut's parameter as float bits, or InvalidOffset.
    uint32_t HalfedgeAuxOffset DEFAULT();
    // Per source edge: surface, emitted wire pair, or retired.
    // It may alias finished edge classification.
    uint32_t WireEdgeMapOffset DEFAULT();
    // Per affected face: expanded subdivision loop, chords, and face-walk work.
    uint32_t FaceLoopOffset DEFAULT();
    // Hash table for grid-cell merge candidates, then representative corners of joined output lines.
    uint32_t TableOffset DEFAULT();
    uint32_t TableMask DEFAULT();
    // Collapse: selected keys/order, radix histograms, and tiled segmented sums.
    uint32_t CollapseOffset DEFAULT();
    // Add two inward vectors or one displacement and a zero vector to each output position during gathering.
    // Store placement directions per unit scalar unless scaled by per-element parameters.
    uint32_t VertexInwardOffset DEFAULT();
    // Optional placement attributes store two directions and a displacement flag per vertex at its base position.
    NamedAttributeRef PlacementFirst DEFAULT(), PlacementSecond DEFAULT(), PlacementMark DEFAULT();
    // For jobs with corner tangents, mark vertices with nonzero placement displacements or use InvalidOffset if absent.
    // Recompute tangents from geometry at render time for faces incident to these vertices.
    uint32_t PlacedOffset DEFAULT(InvalidOffset);
    // Retained neighborhood corners whose authored normals need rebasing after their derived frames change.
    ElementWork RetainedNormalCorners DEFAULT();
    uint32_t RetainedNormalCornerCount DEFAULT();
    // Optional emitted-triangle ordinal -> original triangle, for local render ownership.
    SlotOffset DstTriangleSources DEFAULT();
    // The count scan sizes source element and weight pairs for blending output vertices and corners with provenance.
    SlotOffset Provenance DEFAULT();
    SlotOffset Stencil DEFAULT();
    SurfaceControl Control DEFAULT();
    uint32_t TangentOffset DEFAULT(); // Bezier: per source halfedge its tangent's four floats, then per source halfedge whether it is fixed
    // Store transferred attributes as TopologyAttribute records in domain order.
    // AttributeEnds gives exclusive ends by domain.
    SlotOffset Attributes DEFAULT();
    GpuArray<uint32_t, 4> AttributeEnds DEFAULT();
    // Subdivision uses indices of transferred crease and boundary hole attributes or InvalidOffset.
    uint32_t CreaseEdgeAttribute DEFAULT(InvalidOffset);
    uint32_t CreaseVertexAttribute DEFAULT(InvalidOffset);
    GpuArray<NamedAttributeRef, 6> CornerIndices DEFAULT();
    GpuArray<SurfaceInterpolation, 6> Interpolation DEFAULT();
    uint32_t HoleAttribute DEFAULT(InvalidOffset);
    // For non-manifold subdivision, sharpen descendants below the base vertex count according to base topology.
    // Use zero for other jobs.
    uint32_t BaseVertexCount DEFAULT();
    // Each output index identifies a boolean attribute marking set membership.
    // Pack one four-bit AttributeDomain per output or NoTopologyOutput if absent.
    GpuArray<NamedAttributeRef, MaxTopologyOutputs> Outputs DEFAULT();
    uint32_t OutputDomains DEFAULT(NoTopologyOutputs);
    // Store membership bits per output vertex and face or InvalidOffset without outputs.
    uint32_t VertexMarkOffset DEFAULT(InvalidOffset);
    uint32_t FaceMarkOffset DEFAULT(InvalidOffset);
};
