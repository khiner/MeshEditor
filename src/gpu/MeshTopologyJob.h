#pragma once
#include "gpu/ConnectivityRef.h"
#include "gpu/Element.h"
#include "gpu/ElementLayers.h"
#include "gpu/ElementWork.h"
#include "gpu/MeshTopologyOp.h"
#include "gpu/NamedAttributeRef.h"

GPU_CONSTANT uint32_t TopologyCountQuantities = 5u;
// A job holds each node output it writes in four bits of its OutputDomains, which hold NoTopologyOutput for an output it does not write.
GPU_CONSTANT uint32_t NoTopologyOutput = 15u;
GPU_CONSTANT uint32_t NoTopologyOutputs = 0xffffu;

// The output fields are filled after the count scan, once the host has allocated the output at its exact counts.
// Arena offsets index the arenas the push constants identify by slot.
struct MeshTopologyJob {
    MeshTopologyOp Op DEFAULT();
    uint32_t Flags DEFAULT();
    uint32_t Steps DEFAULT(1); // Extrude region: layers of copies, each moved through the transform once more
    float Param0 DEFAULT();
    float Param1 DEFAULT();
    // Float attributes of the source holding each parameter per element of the domain the operator reads it in, or none to read the parameter.
    NamedAttributeRef Param0Attribute DEFAULT();
    NamedAttributeRef Param1Attribute DEFAULT();
    uint32_t TargetVertex DEFAULT(InvalidOffset);
    vec3 TargetPosition DEFAULT();
    mat3 CopyRotation DEFAULT();
    vec3 CopyTranslation DEFAULT();
    // A plane as its unit normal and offset, positive on the normal's side.
    vec3 PlaneNormal DEFAULT();
    float PlaneOffset DEFAULT();
    // A knife: the mesh-to-clip transform, the target extent in pixels, and the segment in those pixels.
    mat4 ScreenTransform DEFAULT();
    vec2 Extent DEFAULT();
    vec2 KnifeStart DEFAULT();
    vec2 KnifeEnd DEFAULT();
    // A level set's lattice as grid points per axis, whose source vertices are the lattice points in order, grid points before body centers.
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
    // The source's corner layers, with its vertex layers above bit 16.
    // CornerAttributes and VertexAttributes are the output's.
    uint32_t SourceLayers DEFAULT();
    ElementLayers SrcLayers DEFAULT(), DstLayers DEFAULT(); // The source record's and the output record's element layers
    SlotOffset Boolean DEFAULT(); // A boolean's BooleanJob record
    SlotOffset Simplify DEFAULT(); // A simplify's SimplifyJob record, whose elected edges a Decimate collapses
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
    SlotOffset CollapseVertices DEFAULT(); // The selected vertex handles a collapse ranks, or none when it collapses every source vertex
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
    uint32_t StateOffset DEFAULT(); // Two words: whether an extruded region borders unselected faces, then whether a label pass changed a value this round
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
    // Iterating operators: per source face, its label, its region's boundary halfedge count and lowest boundary halfedge, and its walked loop length.
    // Then per source vertex, its edge count and its dissolved edge count.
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
    // Per output vertex: two inward vectors, or one displacement and a zero, that the gather adds to its position.
    // A placing operator's vectors are per-unit directions of its scalars, unless a per-element parameter scales them.
    uint32_t VertexInwardOffset DEFAULT();
    // A placing operator's vertex attributes, which take each output vertex's two directions and whether it is displaced, with every vertex left at its base, or none.
    NamedAttributeRef PlacementFirst DEFAULT(), PlacementSecond DEFAULT(), PlacementMark DEFAULT();
    // Per output vertex whether a placing operator moves it by a scalar that is not zero, for a job with corner tangents, or InvalidOffset.
    // The corner gather leaves the faces at those vertices without tangents, which the renderer then derives from their shape.
    uint32_t PlacedOffset DEFAULT(InvalidOffset);
    // Retained neighborhood corners whose authored normals need rebasing after their derived frames change.
    ElementWork RetainedNormalCorners DEFAULT();
    uint32_t RetainedNormalCornerCount DEFAULT();
    // Optional emitted-triangle ordinal -> original triangle, for local render ownership.
    SlotOffset DstTriangleSources DEFAULT();
    // Pairs of a source element and its weight's bits, which the output vertices and corners whose maps hold a provenance run blend, sized by the count scan.
    SlotOffset Provenance DEFAULT();
    uint32_t TangentOffset DEFAULT(); // Bezier: per source halfedge its tangent's four floats, then per source halfedge whether it is fixed
    // The words of the named attributes the gathers carry, as TopologyAttribute records ordered by domain.
    // AttributeEnds contains the end of each AttributeDomain's run, which starts at the previous domain's end.
    SlotOffset Attributes DEFAULT();
    GpuArray<uint32_t, 4> AttributeEnds DEFAULT();
    // A subdivision's carried crease sharpness attributes, and the hole attribute it marks boundary faces in, as indices of its carried attributes, or InvalidOffset.
    uint32_t CreaseEdgeAttribute DEFAULT(InvalidOffset);
    uint32_t CreaseVertexAttribute DEFAULT(InvalidOffset);
    uint32_t HoleAttribute DEFAULT(InvalidOffset);
    // A non-manifold subdivision's base vertex count, below which each level's vertices are the base vertices' descendants, whose non-manifold topology sharpens them, and zero for any other job.
    uint32_t BaseVertexCount DEFAULT();
    // The output's Bool attributes of the node outputs the job writes, by output index, true at each output element of the output's set.
    // OutputDomains holds each output's AttributeDomain in four bits, or NoTopologyOutput for none.
    GpuArray<NamedAttributeRef, MaxTopologyOutputs> Outputs DEFAULT();
    uint32_t OutputDomains DEFAULT(NoTopologyOutputs);
    // Per output vertex and per output face, the bits of the outputs whose sets hold it, or InvalidOffset for a job without outputs.
    uint32_t VertexMarkOffset DEFAULT(InvalidOffset);
    uint32_t FaceMarkOffset DEFAULT(InvalidOffset);
};
