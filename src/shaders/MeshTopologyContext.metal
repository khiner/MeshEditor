#pragma once
#include "ElementWorkShared.metal"
#include "CornerNormalOffset.metal"
#include "BlockScan.metal"
#include "ConnectivityRead.metal"
#include "gpu/MeshAttributeBit.h"
#include "gpu/MeshTopologyConstant.h"
#include "gpu/MeshTopologyJob.h"
#include "gpu/MeshTopologyPushConstants.h"
#include "gpu/PlaneSide.h"

// Skip OpenSubdiv non-manifold handling in manifold-specialized pipelines.
constant bool ManifoldConstant [[function_constant(uint(MeshTopologyConstant::Manifold))]];
constant bool Manifold = is_function_constant_defined(ManifoldConstant) && ManifoldConstant;

constant uint TopoTagged = 1u;
constant uint TopoKept = 2u;
constant uint TopoInRegion = 4u;
constant uint TopoNeedsCopy = 8u; // A vertex the operation must copy, including a split vertex with unselected users
constant uint TopoRegionEdge = 32u;
constant uint TopoRegionSides = 2u; // State bit: a selected edge creates side faces
constant uint TopoRegionUnselected = 0x80000000u; // Edge classification: at least one unselected face user
constant uint TopoOnBoundary = 16u; // A vertex on a selected face's open edge
constant uint TopoDissolvable = 32u; // A vertex a dissolve may drop once two edges remain at it
constant uint TopoListed = 64u;
constant uint TopoLimitedQueued = 256u;
constant uint TopoRegionMeets = 512u; // A vertex where several inset region parts meet, with one copy per part
constant uint TopoLabelsConverged = 4u;
constant uint TopoRegionsRestored = 8u; // State bit: a dissolved region got its edges back
constant uint TopoSurfaceVertex = 128u; // A dissolve source vertex with at least one face user
constant uint TopoDissolved = 4u;
constant uint TopoWireRemoved = 8u; // A loose edge attached to a dissolved surface vertex
constant uint TopoSurfaceEdge = 16u; // A mapped halfedge belongs to a surviving simple face loop
constant uint TopoSide = 1u; // A halfedge that extrudes a side quad
constant uint TopoSideFlip = 2u; // A side quad wound against the halfedge's own face
constant uint TopoDelOrig = 1u; // State bit: the extruded region borders unselected faces
constant uint TopoCountVertices = 0u;
constant uint TopoCountFaces = 1u;
// Face corners only, with wire corners in a run after their total.
constant uint TopoCountCorners = 2u;
constant uint TopoCountWireCorners = 3u;
constant uint TopoCountProvenance = 4u; // Pairs of the entry's output vertices and corners that blend a provenance run
// This tag selects provenance blending from the following first pair, pair count and source face.
constant uint TopoProvenanceMap = 0xfffffffeu;
constant uint TopoVertexMapWords = 6u;
constant uint TopoCornerMapWords = 8u;

// Compact indices for the second source start at Split.
struct TopoSourceDomain {
    ElementWorkDomain First, Second;
    uint Split;
    uint Handle(uint index) const { return index < Split ? First.Handle(index) : Second.Handle(index - Split); }
    uint Index(uint handle) const {
        const uint first = First.Index(handle);
        if (first != InvalidOffset) return first;
        const uint second = Second.Index(handle);
        return second == InvalidOffset ? second : Split + second;
    }
};
template<typename T> struct TopoSourceValues {
    device const T *Values;
    device const uint *Table;
    TopoSourceDomain Domain;
    T operator[](uint index) const { return Values[Resolve<MeshElementBlockSize>(Table, Domain.Handle(index))]; }
};
struct TopoCornerVertices {
    device const uint *Handles;
    device const uint *Table;
    TopoSourceDomain Vertices;
    uint operator[](uint halfedge) const { return Vertices.Index(Handles[Resolve<MeshElementBlockSize>(Table, halfedge)]); }
};
struct TopoHalfedgeScratch {
    device uint *Values;
    TopoSourceDomain Halfedges;
    device uint &operator[](uint handle) const { return Values[Halfedges.Index(handle)]; }
};

// Output indices map to element handles through a handle run, which may mix retained elements with newly reserved slots.
struct TopoOutputDomain {
    device const BindlessSet &B;
    SlotOffset Handles;
    uint Handle(uint index) const {
        return BindlessBuffer(uint, B, Handles.Slot)[Handles.Offset + index];
    }
};
template<typename T> struct TopoOutputValues {
    device T *Values;
    device const uint *Table;
    TopoOutputDomain Domain;
    device T &operator[](uint index) const { return Values[Resolve<MeshElementBlockSize>(Table, Domain.Handle(index))]; }
};
template<typename T> struct TopoOutputRun {
    device T *Values;
    device const uint *Table;
    uint First;
    device T &operator[](uint index) const { return Values[Resolve<MeshElementBlockSize>(Table, First + index)]; }
};

inline void TopoWriteMap(device uint *map, uint4 sources, float s, float t) {
    map[0] = sources.x;
    map[1] = sources.y;
    map[2] = sources.z;
    map[3] = sources.w;
    map[4] = as_type<uint>(s);
    map[5] = as_type<uint>(t);
}

// Iterate face corners in fan order without wire corners.
// Restrict face traversal to corners with successors.
struct TopoFaceCorners {
    device const packed_uint2 *Items;
    uint Index, End;
    thread TopoFaceCorners &operator++() {
        while (++Index < End && Items[Index].y == InvalidOffset) {}
        return *this;
    }
    TopoFaceCorners begin() const { return Index < End && Items[Index].y == InvalidOffset ? ++TopoFaceCorners(*this) : *this; }
    TopoFaceCorners end() const { return {Items, End, End}; }
    bool operator!=(TopoFaceCorners other) const { return Index != other.Index; }
    uint operator*() const { return Items[Index].x; }
};

struct TopoContext {
    device const BindlessSet &B;
    constant MeshTopologyPushConstants &Pc;
    SlotOffset Batch = {Pc.StorageSlot, Pc.ScratchOffset};

    device uint *Storage() const { return BindlessBufferMutable(uint, B, Batch.Slot); }
    device const MeshTopologyJob *Jobs() const { return reinterpret_cast<device const MeshTopologyJob *>(Storage() + Pc.JobsOffset); }
    device const uint2 *Tiles() const { return reinterpret_cast<device const uint2 *>(Storage() + Pc.TileMapOffset); }
    device uint *Scratch() const { return Storage() + Batch.Offset; }
    uint2 Tile(uint group_id) const { return Tiles()[Pc.FirstTile + group_id]; }

    device uint *Bits(SlotOffset range) const { return BindlessBufferMutable(uint, B, range.Slot) + range.Offset; }
    bool Selected(SlotOffset range, uint i) const { return MaskBit(Bits(range), i); }
    void Select(SlotOffset range, uint i, bool selected = true) const {
        if (range.Slot != InvalidSlot) WriteMaskBit(Bits(range), i, selected);
    }

    device const uint *Table(ElementTables t, uint domain) const {
        const SlotOffset table = domain == 0u ? t.Vertices : domain == 1u ? t.Halfedges : domain == 2u ? t.Faces : domain == 3u ? t.Edges : t.Triangles;
        return BindlessBuffer(uint, B, table.Slot) + table.Offset;
    }
    device const uint *SrcTable(device const MeshTopologyJob &job, uint domain) const { return Table(job.SrcConnectivity.Tables, domain); }
    device const uint *DstTable(device const MeshTopologyJob &job, uint domain) const { return Table(job.DstConnectivity.Tables, domain); }
    uint SrcAddress(device const MeshTopologyJob &job, uint domain, uint handle) const { return Resolve<MeshElementBlockSize>(SrcTable(job, domain), handle); }
    uint DstAddress(device const MeshTopologyJob &job, uint domain, uint handle) const { return Resolve<MeshElementBlockSize>(DstTable(job, domain), handle); }

    TopoSourceDomain SrcVertexDomain(device const MeshTopologyJob &job) const { return {{B, job.SrcVertexWork}, {B, job.Src2Elements[0]}, job.SrcVertexCount}; }
    TopoSourceDomain SrcHalfedgeDomain(device const MeshTopologyJob &job) const { return {{B, job.SrcHalfedgeWork}, {B, job.Src2Elements[1]}, job.SrcHalfedgeCount}; }
    TopoSourceDomain SrcFaceDomain(device const MeshTopologyJob &job) const { return {{B, job.SrcFaceWork}, {B, job.Src2Elements[2]}, job.SrcFaceCount}; }
    TopoSourceDomain SrcEdgeDomain(device const MeshTopologyJob &job) const { return {{B, job.SrcEdgeWork}, {B, job.Src2Elements[3]}, job.SrcEdgeCount}; }
    bool SecondVertex(device const MeshTopologyJob &job, uint v) const { return v - job.SrcVertexCount < job.Src2Counts[0]; }
    bool SecondFace(device const MeshTopologyJob &job, uint f) const { return f - job.SrcFaceCount < job.Src2Counts[2]; }
    TopoCornerVertices SrcCorners(device const MeshTopologyJob &job) const { return {BindlessBuffer(uint,B, Pc.Source.CornerSlot), SrcTable(job, 1u), SrcVertexDomain(job)}; }
    TopoOutputDomain DstVertexDomain(device const MeshTopologyJob &job) const { return {B, job.DstVertexHandles}; }
    TopoOutputDomain DstFaceDomain(device const MeshTopologyJob &job) const { return {B, job.DstFaceHandles}; }
    void SelectDstVertex(device const MeshTopologyJob &job, uint v, bool selected = true) const { Select(job.DstVertexBits, DstAddress(job, 0u, DstVertexDomain(job).Handle(v)), selected); }
    void SelectDstFace(device const MeshTopologyJob &job, uint f, bool selected) const { Select(job.DstFaceBits, DstAddress(job, 2u, DstFaceDomain(job).Handle(f)), selected); }
    void SelectDstEdge(device const MeshTopologyJob &job, uint e, bool selected) const { Select(job.DstEdgeBits, DstAddress(job, 3u, e), selected); }
    TopoOutputRun<uint> DstCorners(device const MeshTopologyJob &job) const { return {BindlessBufferMutable(uint, B, Pc.Destination.CornerSlot), DstTable(job, 1u), job.DstCornerOffset}; }
    ConnectivityView Src(device const MeshTopologyJob &job) const {
        return {B, job.SrcConnectivity};
    }
    ConnectivityView Dst(device const MeshTopologyJob &job) const { return {B, job.DstConnectivity}; }
    TopoSourceValues<Vertex> SrcVertices(device const MeshTopologyJob &job) const { return {BindlessBuffer(Vertex,B, Pc.Source.VertexSlot), SrcTable(job, 0u), SrcVertexDomain(job)}; }
    TopoOutputValues<Vertex> DstVertices(device const MeshTopologyJob &job) const { return {BindlessBufferMutable(Vertex, B, Pc.Destination.VertexSlot), DstTable(job, 0u), DstVertexDomain(job)}; }
    TopoOutputValues<uint> DstFaceTriangles(device const MeshTopologyJob &job) const { return {BindlessBufferMutable(uint, B, Pc.Destination.FaceTriangleStartSlot), DstTable(job, 2u), DstFaceDomain(job)}; }
    TopoOutputRun<packed_uint3> DstTriangles(device const MeshTopologyJob &job) const { return {BindlessBufferMutable(packed_uint3, B, Pc.Destination.TriangleSlot), DstTable(job, 4u), job.DstTriangleOffset}; }
    TopoSourceValues<uchar> SrcEdgeSharpness(device const MeshTopologyJob &job) const { return {BindlessBuffer(uchar,B, Pc.Source.EdgeSharpnessSlot), SrcTable(job, 3u), SrcEdgeDomain(job)}; }
    ElementValues<uchar> DstEdgeSharpness(device const MeshTopologyJob &job) const { return {BindlessBufferMutable(uchar, B, Pc.Destination.EdgeSharpnessSlot), DstTable(job, 3u)}; }
    TopoSourceValues<uchar> SrcFaceSharpness(device const MeshTopologyJob &job) const { return {BindlessBuffer(uchar,B, Pc.Source.FaceSharpnessSlot), SrcTable(job, 2u), SrcFaceDomain(job)}; }
    TopoOutputValues<uchar> DstFaceSharpness(device const MeshTopologyJob &job) const { return {BindlessBufferMutable(uchar, B, Pc.Destination.FaceSharpnessSlot), DstTable(job, 2u), DstFaceDomain(job)}; }
    uint SrcElementPrimitive(device const MeshTopologyJob &job, uint f) const { return BindlessBuffer(uint, B, job.SrcLayers.FacePrimitives.Slot)[job.SrcLayers.FacePrimitives.Offset + SrcFaceDomain(job).Handle(f)]; }
    void SetDstElementPrimitive(device const MeshTopologyJob &job, uint f, uint value) const { BindlessBufferMutable(uint, B, job.DstLayers.FacePrimitives.Slot)[job.DstLayers.FacePrimitives.Offset + DstFaceDomain(job).Handle(f)] = value; }
    BoneDeformVertex SrcBoneDeform(device const MeshTopologyJob &job, uint v, uint group) const {
        return BindlessBuffer(BoneDeformVertex, B, job.SrcLayers.Skin.Slot)[LayerEntryIndex(job.SrcLayers.Skin, SrcVertexDomain(job).Handle(v), group, job.SkinGroups)];
    }
    void SetDstSkin(device const MeshTopologyJob &job, uint v, uint group, BoneDeformVertex value) const {
        BindlessBufferMutable(BoneDeformVertex, B, job.DstLayers.Skin.Slot)[LayerEntryIndex(job.DstLayers.Skin, DstVertexDomain(job).Handle(v), group, job.SkinGroups)] = value;
    }
    MorphTargetVertex SrcMorphTarget(device const MeshTopologyJob &job, uint v, uint target) const {
        return BindlessBuffer(MorphTargetVertex, B, job.SrcLayers.Morph.Slot)[LayerEntryIndex(job.SrcLayers.Morph, SrcVertexDomain(job).Handle(v), target, job.MorphTargetCount)];
    }
    void SetDstMorphTarget(device const MeshTopologyJob &job, uint v, uint target, MorphTargetVertex value) const {
        BindlessBufferMutable(MorphTargetVertex, B, job.DstLayers.Morph.Slot)[LayerEntryIndex(job.DstLayers.Morph, DstVertexDomain(job).Handle(v), target, job.MorphTargetCount)] = value;
    }
    float4 SrcCornerTangent(device const MeshTopologyJob &job, uint h) const { return float4(BindlessBuffer(packed_float4, B, job.SrcLayers.CornerTangent.Slot)[job.SrcLayers.CornerTangent.Offset + h]); }
    void SetDstCornerTangent(device const MeshTopologyJob &job, uint h, float4 value) const { BindlessBufferMutable(packed_float4, B, job.DstLayers.CornerTangent.Slot)[job.DstLayers.CornerTangent.Offset + job.DstCornerOffset + h] = value; }
    float4 SrcCornerColor(device const MeshTopologyJob &job, uint h) const { return float4(BindlessBuffer(packed_float4, B, job.SrcLayers.CornerColor.Slot)[job.SrcLayers.CornerColor.Offset + h]); }
    void SetDstCornerColor(device const MeshTopologyJob &job, uint h, float4 value) const { BindlessBufferMutable(packed_float4, B, job.DstLayers.CornerColor.Slot)[job.DstLayers.CornerColor.Offset + job.DstCornerOffset + h] = value; }
    float2 SrcCornerUv(device const MeshTopologyJob &job, uint set, uint h) const { return float2(BindlessBuffer(packed_float2, B, job.SrcLayers.CornerUvs[set].Slot)[job.SrcLayers.CornerUvs[set].Offset + h]); }
    void SetDstCornerUv(device const MeshTopologyJob &job, uint set, uint h, float2 value) const { BindlessBufferMutable(packed_float2, B, job.DstLayers.CornerUvs[set].Slot)[job.DstLayers.CornerUvs[set].Offset + job.DstCornerOffset + h] = value; }
    float4 SrcVertexColor(device const MeshTopologyJob &job, uint v) const { return float4(BindlessBuffer(packed_float4, B, job.SrcLayers.VertexColor.Slot)[job.SrcLayers.VertexColor.Offset + SrcVertexDomain(job).Handle(v)]); }
    void SetDstVertexColor(device const MeshTopologyJob &job, uint v, float4 value) const { BindlessBufferMutable(packed_float4, B, job.DstLayers.VertexColor.Slot)[job.DstLayers.VertexColor.Offset + DstVertexDomain(job).Handle(v)] = value; }
    TopoSourceValues<packed_float3> SrcVertexNormals(device const MeshTopologyJob &job) const { return {BindlessBuffer(packed_float3,B, Pc.Source.BaseVertexNormalSlot), SrcTable(job, 0u), SrcVertexDomain(job)}; }
    TopoSourceValues<packed_float3> SrcFaceNormals(device const MeshTopologyJob &job) const { return {BindlessBuffer(packed_float3,B, Pc.Source.BaseFaceNormalSlot), SrcTable(job, 2u), SrcFaceDomain(job)}; }
    device const uint *Lists(device const MeshTopologyJob &job) const { return BindlessBuffer(uint, B, Pc.ListSlot) + job.ListOffset; }
    float3 SrcPosition(device const MeshTopologyJob &job, uint v) const { return float3(SrcVertices(job)[v].Position); }
    uint2 SrcFan(device const MeshTopologyJob &job, uint v) const { return Src(job).Incoming(SrcVertexDomain(job).Handle(v)); }
    uint SrcFanCorner(device const MeshTopologyJob &job, uint index) const { return Src(job).FanCorner(index); }
    TopoFaceCorners SrcFaceCorners(device const MeshTopologyJob &job, uint v) const {
        const ConnectivityFan fan = Src(job).Fan(SrcVertexDomain(job).Handle(v));
        return {fan.Items, fan.First, fan.First + fan.Count};
    }
    // The first face corner in `v`'s fan, or InvalidOffset at a vertex without one.
    uint SrcFaceCornerAt(device const MeshTopologyJob &job, uint v) const {
        const TopoFaceCorners first = SrcFaceCorners(job, v).begin();
        return first.Index < first.End ? *first : InvalidOffset;
    }
    // Prefer the first face corner, then first wire corner, then first source halfedge for attributes.
    uint SrcAnyCornerAt(device const MeshTopologyJob &job, uint v) const {
        const uint face = SrcFaceCornerAt(job, v);
        const uint2 fan = SrcFan(job, v);
        return face != InvalidOffset ? face : fan.y ? SrcFanCorner(job, fan.x) : SrcHalfedgeDomain(job).Handle(0u);
    }

    uint SrcFaceOf(device const MeshTopologyJob &job, uint h) const { return h == InvalidOffset ? InvalidOffset : SrcFaceDomain(job).Index(Src(job).HalfedgeFace(h)); }
    uint SrcPrev(device const MeshTopologyJob &job, uint h) const { return Src(job).Previous(h); }
    uint SrcFrom(device const MeshTopologyJob &job, uint h) const { return SrcCorners(job)[SrcPrev(job, h)]; }
    uint2 SrcFaceRange(device const MeshTopologyJob &job, uint f) const { return Src(job).FaceHalfedges(SrcFaceDomain(job).Handle(f)); }
    uint SrcOpposite(device const MeshTopologyJob &job, uint h) const { return Src(job).Opposite(h); }
    uint SrcEdge(device const MeshTopologyJob &job, uint h) const { return SrcEdgeDomain(job).Index(Src(job).Edge(h)); }
    uint SrcEdgeHalfedge(device const MeshTopologyJob &job, uint e) const { return Src(job).EdgeHalfedge(SrcEdgeDomain(job).Handle(e)); }
    bool SrcEdgeFirst(device const MeshTopologyJob &job, uint h) const { return Src(job).EdgeFirst(h); }
    // The job's flags may select everything, or the elements in its list in place of the source bits.
    bool SrcSelectedVertex(device const MeshTopologyJob &job, uint v) const {
        if (v >= job.SrcVertexCount) return false;
        if (job.Flags & TopologyFlagSelectAll) return true;
        if (job.Flags & TopologyFlagListSelects) return (FlagVertices(job)[v] & TopoListed) != 0u;
        return Scratch()[job.SelectionOffset+v]!=0u;
    }
    bool SrcSelectedEdge(device const MeshTopologyJob &job, uint e) const {
        if (e >= job.SrcEdgeCount) return false;
        if (job.Flags & TopologyFlagSelectAll) return true;
        return Scratch()[job.SelectionOffset+job.SrcVertexCount+e]!=0u;
    }
    bool SrcSelectedFace(device const MeshTopologyJob &job,uint f) const {
        if (f>=job.SrcFaceCount) return false;
        if (job.Op == MeshTopologyOp::DeleteFaces && job.Param0Attribute.ValuesSlot != InvalidSlot)
            return ReadNamedAttribute(B,job.Param0Attribute,AttributeType::Bool,SrcFaceDomain(job).Handle(f)).x != 0u;
        return (job.Flags&TopologyFlagSelectAll) || Scratch()[job.SelectionOffset+job.SrcVertexCount+job.SrcHalfedgeCount+f]!=0u;
    }

    device uint *FlagVertices(device const MeshTopologyJob &job) const { return Scratch() + job.FlagVertexOffset; }
    device uint *VertexTargets(device const MeshTopologyJob &job) const { return Scratch() + job.VertexTargetOffset; }
    device uint *State(device const MeshTopologyJob &job) const { return Scratch() + job.StateOffset; }
    bool DelOrig(device const MeshTopologyJob &job) const { return job.Op == MeshTopologyOp::InsetRegion || (State(job)[0] & TopoDelOrig) != 0u; }
    // The label run contains four face arrays then two vertex arrays.
    uint LabelRun(device const MeshTopologyJob &job, uint index) const { return job.LabelOffset + min(index, 4u) * job.SrcFaceCount + (index > 4u ? job.SrcVertexCount : 0u); }
    device uint *FaceLabels(device const MeshTopologyJob &job) const { return Scratch() + LabelRun(job, 0u); }
    device uint *RegionBoundary(device const MeshTopologyJob &job) const { return Scratch() + LabelRun(job, 1u); }
    device uint *RegionStart(device const MeshTopologyJob &job) const { return Scratch() + LabelRun(job, 2u); }
    device uint *WalkLength(device const MeshTopologyJob &job) const { return Scratch() + LabelRun(job, 3u); }
    device uint *VertexEdgeTotal(device const MeshTopologyJob &job) const { return Scratch() + LabelRun(job, 4u); }
    device uint *VertexEdgeDissolved(device const MeshTopologyJob &job) const { return Scratch() + LabelRun(job, 5u); }
    TopoHalfedgeScratch HalfedgeAux(device const MeshTopologyJob &job) const { return {Scratch() + job.HalfedgeAuxOffset, SrcHalfedgeDomain(job)}; }
    device uint *EdgeParams(device const MeshTopologyJob &job) const { return Scratch() + job.HalfedgeAuxOffset; }
    device uint *WireEdgeMap(device const MeshTopologyJob &job) const { return Scratch() + job.WireEdgeMapOffset; }
    float3 TransformCopy(device const MeshTopologyJob &job, float3 p) const { return job.CopyRotation.Unpack() * p + float3(job.CopyTranslation); }
    float PlaneDistance(device const MeshTopologyJob &job, float3 p) const { return dot(float3(job.PlaneNormal), p) - job.PlaneOffset; }
    PlaneSideKind PlaneSide(device const MeshTopologyJob &job, float3 p) const { return PlaneSideOf(PlaneDistance(job, p), p, PlaneSideTolerance); }
    device uint *Table(device const MeshTopologyJob &job) const { return Scratch() + job.TableOffset; }
    device packed_float3 *Inward(device const MeshTopologyJob &job, uint d, uint slot) const { return reinterpret_cast<device packed_float3 *>(Scratch() + job.VertexInwardOffset) + 2u * d + slot; }
    uint SrcNext(device const MeshTopologyJob &job, uint h) const { return Src(job).Next(h); }
    TopoHalfedgeScratch DissolvePrevious(device const MeshTopologyJob &job) const { return {Scratch() + job.FaceLoopOffset, SrcHalfedgeDomain(job)}; }
    TopoHalfedgeScratch FlagHalfedges(device const MeshTopologyJob &job) const { return {Scratch() + job.FlagHalfedgeOffset, SrcHalfedgeDomain(job)}; }
    device uint *FlagFaces(device const MeshTopologyJob &job) const { return Scratch() + job.FlagFaceOffset; }
    device uint *Counts(device const MeshTopologyJob &job, uint quantity) const { return Scratch() + job.CountsOffset + quantity * job.CountEntries; }
    // Face corners and wire corners occupy separate runs of the same output allocation.
    void WriteCounts(device const MeshTopologyJob &job, uint entry, uint3 counts, uint wire_corners = 0u, uint provenance = 0u) const {
        Counts(job, TopoCountVertices)[entry] = counts.x;
        Counts(job, TopoCountFaces)[entry] = counts.y;
        Counts(job, TopoCountCorners)[entry] = counts.z;
        Counts(job, TopoCountWireCorners)[entry] = wire_corners;
        Counts(job, TopoCountProvenance)[entry] = provenance;
    }
    device packed_uint2 *Provenance(device const MeshTopologyJob &job) const { return reinterpret_cast<device packed_uint2 *>(BindlessBufferMutable(uint, B, job.Provenance.Slot) + job.Provenance.Offset); }
    uint WireCornerOffset(device const MeshTopologyJob &job, uint entry) const {
        return Counts(job, TopoCountCorners)[job.CountEntries - 1u] + Counts(job, TopoCountWireCorners)[entry];
    }
    uint Span(device const MeshTopologyJob &job, uint quantity, uint entry) const { return Counts(job, quantity)[entry + 1u] - Counts(job, quantity)[entry]; }
    // The output corner one past an entry's first wire corner, which its wire edge maps to.
    uint WireEdgeCorner(device const MeshTopologyJob &job, uint entry) const { return job.DstCornerOffset + WireCornerOffset(job, entry) + 1u; }
    uint VertexEntry(uint v) const { return v; }
    uint HalfedgeEntry(device const MeshTopologyJob &job, uint h) const { return job.SrcVertexCount + SrcHalfedgeDomain(job).Index(h); }
    uint FaceEntry(device const MeshTopologyJob &job, uint f) const { return job.SrcVertexCount + job.SrcHalfedgeCount + f; }
    device uint *VertexMap(device const MeshTopologyJob &job) const { return Scratch() + job.VertexMapOffset; }
    device uint *CornerMap(device const MeshTopologyJob &job) const { return Scratch() + job.CornerMapOffset; }
    device uint *FaceMap(device const MeshTopologyJob &job) const { return Scratch() + job.FaceMapOffset; }
    device packed_uint2 *CornerProvenance(device const MeshTopologyJob &job) const { return reinterpret_cast<device packed_uint2 *>(Scratch() + job.CornerProvenanceOffset); }

    TopoOutputValues<packed_uint2> DstFaceRanges(device const MeshTopologyJob &job) const { return {BindlessBufferMutable(packed_uint2, B, job.DstConnectivity.FaceRangesSlot), DstTable(job, 2u), DstFaceDomain(job)}; }
    TopoOutputRun<uint> DstHalfedgeFaces(device const MeshTopologyJob &job) const { return {BindlessBufferMutable(uint, B, job.DstConnectivity.HalfedgeFacesSlot), DstTable(job, 1u), job.DstCornerOffset}; }
    TopoOutputRun<uint> DstOpposites(device const MeshTopologyJob &job) const { return {BindlessBufferMutable(uint, B, job.DstConnectivity.OppositesSlot), DstTable(job, 1u), job.DstCornerOffset}; }
    uint2 DstFaceRange(device const MeshTopologyJob &job, uint f) const { return Dst(job).FaceHalfedges(DstFaceDomain(job).Handle(f)) - job.DstCornerOffset; }
    // An output element interpolates four sources bilinearly: lerp(lerp(a, b, s), lerp(d, c, s), t).
    // Use marks bits for output membership of vertices, faces and corner edges.
    void WriteVertexMap4(device const MeshTopologyJob &job, uint d, uint4 sources, float s, float t, uint marks = 0u) const {
        TopoWriteMap(VertexMap(job) + TopoVertexMapWords * d, sources, s, t);
        if (job.VertexMarkOffset != InvalidOffset) Scratch()[job.VertexMarkOffset + d] = marks;
    }
    void WriteVertexMap(device const MeshTopologyJob &job, uint d, uint a, uint b, float weight, uint marks = 0u) const { WriteVertexMap4(job, d, uint4(a, b, b, a), weight, 0.f, marks); }
    void WriteVertexProvenance(device const MeshTopologyJob &job, uint d, uint first, uint count, uint face) const {
        WriteVertexMap4(job, d, uint4(TopoProvenanceMap, first, count, face), 0.f, 0.f);
    }
    uint CornerEdgeSource(device const MeshTopologyJob &job, uint d) const { return CornerMap(job)[TopoCornerMapWords * d + 6u]; }
    bool CornerSelected(device const MeshTopologyJob &job, uint d) const { return (CornerMap(job)[TopoCornerMapWords * d + 7u] & 1u) != 0u; }
    uint CornerMarks(device const MeshTopologyJob &job, uint d) const { return CornerMap(job)[TopoCornerMapWords * d + 7u] >> 1u; }
    void WriteCorner(device const MeshTopologyJob &job, uint d, uint v_out, uint a, uint b, float weight, uint edge_source, bool selected, uint marks = 0u) const {
        WriteCorner4(job, d, v_out, uint4(a, b, b, a), weight, 0.f, edge_source, selected, marks);
    }
    void WriteCorner4(device const MeshTopologyJob &job, uint d, uint v_out, uint4 sources, float s, float t, uint edge_source, bool selected, uint marks = 0u) const {
        DstCorners(job)[d] = DstVertexDomain(job).Handle(v_out);
        if (job.CornerAttributes & (MeshAttributeBit_Normal | MeshAttributeBit_Tangent)) CornerProvenance(job)[d].x = v_out;
        device uint *map = CornerMap(job) + TopoCornerMapWords * d;
        TopoWriteMap(map, sources, s, t);
        map[6] = edge_source;
        map[7] = (selected ? 1u : 0u) | marks << 1u;
    }
    // An output corner blends the provenance pairs from `first`, whose sources are source corners.
    void WriteCornerProvenance(device const MeshTopologyJob &job, uint d, uint v_out, uint first, uint count, uint edge_source, bool selected) const {
        WriteCorner4(job, d, v_out, uint4(TopoProvenanceMap, first, count, 0u), 0.f, 0.f, edge_source, selected);
    }
};
// Return zero for zero-length vectors, including coincident endpoints and zero-area face normals.
inline float3 TopoDirection(float3 v) { return dot(v, v) > 0.f ? normalize(v) : float3(0.f); }
#define TOPOLOGY_ARGS uint lane [[thread_index_in_threadgroup]], uint group_id [[threadgroup_position_in_grid]], device const BindlessSet &bindless [[buffer(BufferIndex_Bindless)]], constant MeshTopologyPushConstants &pc [[buffer(BufferIndex_PushConstants)]]
#define TOPOLOGY_CONTEXT const TopoContext ctx{bindless, pc}; const uint2 tile = ctx.Tile(group_id); device const MeshTopologyJob &job = ctx.Jobs()[tile.x]
#define TOPOLOGY_THREAD(index) TOPOLOGY_CONTEXT; const uint index = tile.y * ScanTileSize + lane

// The source elements an output element blends with their weights: a map's four bilinear sources, or its provenance run.
struct TopoSources {
    uint Count;
    bool Blended; // More than one source carries weight
    uint NearestIndex;
    uint4 Four;
    float4 Weights;
    device const packed_uint2 *Pairs;

    uint Source(uint i) const { return Pairs ? Pairs[i].x : Four[i]; }
    float Weight(uint i) const { return Pairs ? as_type<float>(Pairs[i].y) : Weights[i]; }
    uint Nearest() const { return Source(NearestIndex); }
    static TopoSources Single(uint source) { return {1u, false, 0u, uint4(source), float4(1.f, 0.f, 0.f, 0.f), nullptr}; }
    template<typename Read> auto Blend(Read read) const {
        auto value = read(Source(0u)) * Weight(0u);
        for (uint i = 1u; i < Count; ++i) value += read(Source(i)) * Weight(i);
        return value;
    }
};
inline float4 TopoBilinearWeights(float s, float t) { return float4((1.f - s) * (1.f - t), s * (1.f - t), s * t, (1.f - s) * t); }
inline TopoSources TopoSourcesOf(TopoContext ctx, device const MeshTopologyJob &job, device const uint *map) {
    if (map[0] == TopoProvenanceMap) {
        device const packed_uint2 *pairs = ctx.Provenance(job) + map[1];
        const uint count = map[2];
        uint nearest = 0u;
        float best = -INFINITY;
        for (uint i = 0u; i < count; ++i) {
            const float weight = as_type<float>(pairs[i].y);
            if (weight > best) {
                best = weight;
                nearest = i;
            }
        }
        return {count, count > 1u, nearest, uint4(0u), float4(0.f), pairs};
    }
    const float s = as_type<float>(map[4]), t = as_type<float>(map[5]);
    return {4u, s != 0.f || t != 0.f, t < 0.5f ? (s < 0.5f ? 0u : 1u) : (s < 0.5f ? 3u : 2u), uint4(map[0], map[1], map[2], map[3]), TopoBilinearWeights(s, t), nullptr};
}

inline TopologyAttribute TopoAttribute(TopoContext ctx, device const MeshTopologyJob &job, uint i) {
    return reinterpret_cast<device const TopologyAttribute *>(BindlessBuffer(uint, ctx.B, job.Attributes.Slot) + job.Attributes.Offset)[i];
}
inline uint2 TopoAttributeRun(device const MeshTopologyJob &job, AttributeDomain domain) {
    const uint d = uint(domain);
    return uint2(d ? job.AttributeEnds[d - 1u] : 0u, job.AttributeEnds[d]);
}
inline uint4 TopoReadAttribute(TopoContext ctx, TopologyAttribute attribute, uint handle) {
    if (handle == InvalidOffset || attribute.Source.ValuesSlot == InvalidSlot) return uint4(attribute.Default[0], attribute.Default[1], attribute.Default[2], attribute.Default[3]);
    return ReadNamedAttribute(ctx.B, attribute.Source, attribute.Type, handle);
}
inline float TopoParamAt(TopoContext ctx, NamedAttributeRef attribute, float fallback, uint handle) {
    return attribute.ValuesSlot == InvalidSlot ? fallback : as_type<float>(ReadNamedAttribute(ctx.B, attribute, AttributeType::Float, handle).x);
}
inline float TopoParam0Vertex(TopoContext ctx, device const MeshTopologyJob &job, uint v) { return TopoParamAt(ctx, job.Param0Attribute, job.Param0, ctx.SrcVertexDomain(job).Handle(v)); }
// A placing operator's linked Param0 value at an element, which scales its directions, or one where Param0 places them.
inline float TopoUnit0At(TopoContext ctx, device const MeshTopologyJob &job, uint handle) { return TopoParamAt(ctx, job.Param0Attribute, 1.f, handle); }
inline float TopoUnit0Vertex(TopoContext ctx, device const MeshTopologyJob &job, uint v) { return TopoUnit0At(ctx, job, ctx.SrcVertexDomain(job).Handle(v)); }
inline float TopoUnit0Edge(TopoContext ctx, device const MeshTopologyJob &job, uint e) { return TopoUnit0At(ctx, job, ctx.SrcEdgeDomain(job).Handle(e)); }
inline void TopoWriteAttribute(TopoContext ctx, TopologyAttribute attribute, uint handle, uint4 value) {
    WriteNamedAttribute(ctx.B, attribute.Destination, attribute.Type, handle, value);
}
// Set output membership from marks after copying attributes.
inline void TopoWriteOutputs(TopoContext ctx, device const MeshTopologyJob &job, AttributeDomain domain, uint handle, uint marks) {
    for (uint i = 0u; i < MaxTopologyOutputs; ++i) {
        if (((marks >> i) & 1u) && ((job.OutputDomains >> (4u * i)) & 15u) == uint(domain)) WriteNamedAttribute(ctx.B, job.Outputs[i], AttributeType::Bool, handle, uint4(1u, 0u, 0u, 0u));
    }
}
inline void TopoCopyAttributes(TopoContext ctx, device const MeshTopologyJob &job, AttributeDomain domain, uint handle, uint source) {
    const uint2 run = TopoAttributeRun(job, domain);
    for (uint i = run.x; i < run.y; ++i) {
        const TopologyAttribute attribute = TopoAttribute(ctx, job, i);
        auto value = TopoReadAttribute(ctx, attribute, source);
        if (domain == AttributeDomain::Face && attribute.IsIndex && value.x == InvalidOffset) value.x = source;
        TopoWriteAttribute(ctx, attribute, handle, value);
    }
}
// Floats blend by weight, and ints and bools take the nearest source.
template<typename Read>
inline uint4 TopoBlendAttribute(TopologyAttribute attribute, TopoSources sources, Read read) {
    if (attribute.Type == AttributeType::Int || attribute.Type == AttributeType::Bool) return read(sources.Nearest());
    return as_type<uint4>(sources.Blend([&](uint source) { return as_type<float4>(read(source)); }));
}

inline bool TopoTransformsCopies(device const MeshTopologyJob &job) { return (job.Flags & TopologyFlagTransformCopies) != 0u; }

// Move extruded regions onto copied vertices at unselected neighbors and duplicate isolated regions.
inline bool TopoRegionMoves(TopoContext ctx, device const MeshTopologyJob &job) { return TopologyBaseOp(job.Op) == MeshTopologyOp::ExtrudeRegion && ctx.DelOrig(job); }
inline bool TopoRegionDuplicates(TopoContext ctx, device const MeshTopologyJob &job) {
    return TopologyBaseOp(job.Op) == MeshTopologyOp::DuplicateGeometry || (TopologyBaseOp(job.Op) == MeshTopologyOp::ExtrudeRegion && !ctx.DelOrig(job));
}

inline uint TopoRegionEdgeFaces(TopoContext ctx, device const MeshTopologyJob &job, uint e) { return ctx.EdgeParams(job)[2u*e]&~TopoRegionUnselected; }
inline bool TopoRegionHasSides(TopoContext ctx, device const MeshTopologyJob &job) { return (ctx.State(job)[0]&TopoRegionSides)!=0u; }
inline bool TopoRegionKeepsVertex(TopoContext ctx, device const MeshTopologyJob &job, uint v) {
    const uint flags=ctx.FlagVertices(job)[v];
    return !(flags&TopoInRegion) || !ctx.DelOrig(job) || (flags&TopoNeedsCopy);
}
inline uint TopoRegionLayerVertex(TopoContext ctx, device const MeshTopologyJob &job, uint v, uint layer) {
    const bool only_top=TopoRegionHasSides(ctx,job) && !(ctx.FlagVertices(job)[v]&TopoOnBoundary);
    return ctx.Counts(job,TopoCountVertices)[v]+uint(TopoRegionKeepsVertex(ctx,job,v))+(only_top ? 0u : layer-1u);
}
inline bool TopoRegionConnectsVertex(TopoContext ctx, device const MeshTopologyJob &job, uint v) {
    return (ctx.FlagVertices(job)[v]&(TopoInRegion|TopoRegionEdge))==TopoInRegion;
}

inline int3 TopoMergeCell(float3 p, float distance) { return int3(floor(p / max(distance, 1e-9f))); }
inline uint TopoCellHash(int3 cell) {
    return (uint(cell.x) * 73856093u) ^ (uint(cell.y) * 19349663u) ^ (uint(cell.z) * 83492791u);
}
inline bool TopoEdgeDissolved(TopoContext ctx, device const MeshTopologyJob &job, uint h) { return (ctx.FlagHalfedges(job)[h] & TopoDissolved) != 0u; }

// A core without faces contains only whole lines, each as the two corners at its ends, since face corners come with their faces.
inline bool TopoLineCore(device const MeshTopologyJob &job) { return job.SrcFaceCount == 0u; }

inline uint TopoRemainingEdges(TopoContext ctx, device const MeshTopologyJob &job, uint v) { return ctx.VertexEdgeTotal(job)[v] - ctx.VertexEdgeDissolved(job)[v]; }
// Remove isolated face vertices and dissolvable degree-two vertices, plus dissolvable isolated points in vertex mode.
inline bool TopoVertexRemoved(TopoContext ctx, device const MeshTopologyJob &job, uint v) {
    if (!TopologyIsDissolve(job.Op)) return false;
    const uint flags=ctx.FlagVertices(job)[v];
    const uint remaining = TopoRemainingEdges(ctx, job, v);
    if (remaining==0u) return (flags&TopoSurfaceVertex)!=0u || (job.Op==MeshTopologyOp::DissolveVertices && (flags&TopoDissolvable)!=0u);
    return remaining == 2u && (flags & TopoDissolvable) != 0u;
}

// Count mapped corners after removing repeated targets and deleted vertices.
inline uint TopoMappedLoopLength(TopoContext ctx, device const MeshTopologyJob &job, uint f) {
    const uint2 range = ctx.SrcFaceRange(job, f);
    if (!TopologyIsMerge(job.Op) && !TopologyIsDissolve(job.Op)) return range.y - range.x;
    const auto corners = ctx.SrcCorners(job);
    device const uint *targets = ctx.VertexTargets(job);
    uint count = 0u, first = InvalidOffset, previous = InvalidOffset;
    for (uint h = range.x; h < range.y; ++h) {
        const uint v = corners[h];
        if (TopoVertexRemoved(ctx, job, v)) continue;
        const uint m = targets[v];
        if (m == previous) continue;
        if (first == InvalidOffset) first = m;
        previous = m;
        ++count;
    }
    return count > 1u && previous == first ? count - 1u : count;
}

// The boundary halfedge after `h` around a dissolved region: the next in its face, crossing every dissolved edge it meets.
inline uint TopoNextBoundary(TopoContext ctx, device const MeshTopologyJob &job, uint h) {
    uint n = ctx.SrcNext(job, h);
    for (uint i = 0u; i < 4096u && TopoEdgeDissolved(ctx, job, n); ++i) n = ctx.SrcNext(job, ctx.SrcOpposite(job, n));
    return n;
}

// Whether another part of the dissolved region `root` meets the end of its border halfedge `h` at that vertex alone.
// An edge that remains inside the region is no border.
inline bool TopoRegionPinched(TopoContext ctx, device const MeshTopologyJob &job, uint root, uint h) {
    const auto inside = [&](uint f) { return f != InvalidOffset && ctx.FaceLabels(job)[f] == root; };
    if (inside(ctx.SrcFaceOf(job, ctx.SrcOpposite(job, h)))) return false;
    for (const auto item : ctx.Src(job).Fan(ctx.SrcVertexDomain(job).Handle(ctx.SrcCorners(job)[h]))) {
        if (item.x != h && item.y != InvalidOffset && inside(ctx.SrcFaceDomain(job).Index(item.y)) &&
            !inside(ctx.SrcFaceOf(job, ctx.SrcOpposite(job, item.x)))) return true;
    }
    return false;
}

// Walks a region's boundary from its start halfedge and counts the corners that remain, emitting them when `base` is valid.
// Returns zero when one loop cannot represent the region: it has several boundaries, is pinched, or would keep a vertex twice in a row.
inline uint TopoWalkRegion(TopoContext ctx, device const MeshTopologyJob &job, uint root, uint fd, uint base) {
    const uint start = ctx.RegionStart(job)[root];
    const uint boundary = ctx.RegionBoundary(job)[root];
    if (start == InvalidOffset || boundary == 0u) return 0u;
    const auto corners = ctx.SrcCorners(job);
    device const uint *vertex_offsets = ctx.Counts(job, TopoCountVertices);
    uint h = start, steps = 0u, kept = 0u, first = InvalidOffset, previous = InvalidOffset;
    do {
        if (++steps > boundary) return 0u;
        const uint v = corners[h];
        if (!TopoVertexRemoved(ctx, job, v)) {
            if (base != InvalidOffset) ctx.WriteCorner(job, base + kept, vertex_offsets[v], h, h, 0.f, h, ctx.SrcSelectedEdge(job, ctx.SrcEdge(job, h)));
            if (v == previous) return 0u;
            if (kept++ == 0u) first = v;
            previous = v;
        }
        h = TopoNextBoundary(ctx, job, h);
    } while (h != start);
    return steps == boundary && first != previous ? kept : 0u;
}

// Whether a dissolve emits a source face's own loop, which happens when its region root's walk failed.
inline bool TopoDissolveOwnLoop(TopoContext ctx, device const MeshTopologyJob &job, uint f) {
    const uint root = ctx.FaceLabels(job)[f];
    return ctx.WalkLength(job)[root] == 0u;
}

// Whether the selection deletes h's edge directly.
// Face deletion instead drops edges with no surviving face.
inline bool TopoEdgeDeleted(TopoContext ctx, device const MeshTopologyJob &job, uint h) {
    if (job.Op==MeshTopologyOp::DeleteVertices) {
        const auto corners=ctx.SrcCorners(job);
        return ctx.SrcSelectedVertex(job,corners[h]) || ctx.SrcSelectedVertex(job,ctx.SrcFrom(job, h));
    }
    return TopologyDeletesEdges(job.Op) && ctx.SrcSelectedEdge(job,ctx.SrcEdge(job,h));
}

inline bool TopoFaceDeleted(TopoContext ctx, device const MeshTopologyJob &job, uint f) {
    const uint2 range = ctx.SrcFaceRange(job, f);
    switch (job.Op) {
        case MeshTopologyOp::Wireframe:
            return (job.Flags & TopologyFlagWireReplace) && ctx.SrcSelectedFace(job, f);
        case MeshTopologyOp::DeleteVertices:
            for (uint h = range.x; h < range.y; ++h) {
                if (ctx.SrcSelectedVertex(job, ctx.SrcCorners(job)[h])) return true;
            }
            return false;
        case MeshTopologyOp::DeleteEdges:
        case MeshTopologyOp::DeleteOnlyEdgesFaces:
            for (uint h = range.x; h < range.y; ++h) {
                if (ctx.SrcSelectedEdge(job, ctx.SrcEdge(job, h))) return true;
            }
            return false;
        case MeshTopologyOp::DeleteFaces:
        case MeshTopologyOp::DeleteOnlyFaces:
        case MeshTopologyOp::ExtrudeFacesIndividual:
        case MeshTopologyOp::InsetIndividual:
            return ctx.SrcSelectedFace(job, f);
        case MeshTopologyOp::KeepSelectedFaces:
            return !ctx.SrcSelectedFace(job, f);
        case MeshTopologyOp::MergeAtTarget:
        case MeshTopologyOp::MergeByDistance:
        case MeshTopologyOp::MergeCollapse:
        case MeshTopologyOp::Decimate:
        case MeshTopologyOp::DissolveDegenerate:
            return TopoMappedLoopLength(ctx, job, f) < 3u;
        default:
            return false;
    }
}

inline bool TopoVertexKept(TopoContext ctx, device const MeshTopologyJob &job, uint v) {
    const uint flags = ctx.FlagVertices(job)[v];
    switch (job.Op) {
        case MeshTopologyOp::ExtrudeRegion: return TopoRegionKeepsVertex(ctx,job,v);
        case MeshTopologyOp::ReplaceFaces: return !(flags & TopoListed);
        case MeshTopologyOp::Wireframe: return !(flags & TopoInRegion) || (flags & TopoKept);
        case MeshTopologyOp::DeleteVertices: return !ctx.SrcSelectedVertex(job, v);
        case MeshTopologyOp::DeleteLoose:
        case MeshTopologyOp::DeleteEdges:
        case MeshTopologyOp::DeleteFaces: return (flags & TopoTagged) == 0u || (flags & TopoKept) != 0u;
        case MeshTopologyOp::KeepSelectedFaces: return (flags & TopoKept) != 0u || (job.SelectionElement==Element::Vertex && ctx.SrcSelectedVertex(job,v));
        case MeshTopologyOp::BevelEdges:
        case MeshTopologyOp::BevelVertices: return (flags & TopoInRegion) == 0u;
        case MeshTopologyOp::MergeAtTarget:
        case MeshTopologyOp::MergeByDistance:
        case MeshTopologyOp::MergeCollapse:
        case MeshTopologyOp::Decimate:
        case MeshTopologyOp::DissolveDegenerate: return ctx.VertexTargets(job)[v] == v;
        case MeshTopologyOp::DissolveVertices:
        case MeshTopologyOp::DissolveEdges:
        case MeshTopologyOp::RotateEdges:
        case MeshTopologyOp::DissolveFaces:
        case MeshTopologyOp::DissolveLimited: return !TopoVertexRemoved(ctx, job, v);
        default: return true;
    }
}

// How many copies a source vertex gains, placed right after its own output.
inline uint TopoVertexCopies(TopoContext ctx, device const MeshTopologyJob &job, uint v) {
    const uint flags = ctx.FlagVertices(job)[v];
    switch (TopologyBaseOp(job.Op)) {
        case MeshTopologyOp::ExtrudeVertices: return uint(ctx.SrcSelectedVertex(job, v));
        case MeshTopologyOp::Wireframe: return (flags & TopoInRegion) ? 2u + uint((flags & TopoOnBoundary) != 0u) : 0u;
        case MeshTopologyOp::ExtrudeRegion:
            if (!(flags & TopoInRegion)) return 0u;
            if (job.Op==MeshTopologyOp::ExtrudeRegion) return TopoRegionHasSides(ctx,job) && !(flags&TopoOnBoundary) ? 1u : job.Steps;
            return !ctx.DelOrig(job) || (flags & (TopoNeedsCopy | TopoOnBoundary)) ? job.Steps : 0u;
        case MeshTopologyOp::DuplicateGeometry: return (flags & TopoInRegion) ? 1u : 0u;
        case MeshTopologyOp::SplitGeometry:
        case MeshTopologyOp::ExtrudeEdges: return (flags & TopoNeedsCopy) ? 1u : 0u;
        default: return 0u;
    }
}

inline bool TopoFaceUsesCopy(TopoContext ctx, device const MeshTopologyJob &job, bool face_selected, uint v) {
    if (!face_selected) return false;
    if (job.Op != MeshTopologyOp::SplitGeometry && !TopoRegionMoves(ctx, job)) return false;
    return TopoVertexCopies(ctx, job, v) != 0u;
}

// A rim halfedge belongs to the only selected face on its edge.
inline bool TopoRimHalfedge(TopoContext ctx, device const MeshTopologyJob &job, uint h) {
    return ctx.SrcSelectedFace(job, ctx.SrcFaceOf(job, h)) && (ctx.FlagHalfedges(job)[h] & TopoSide) != 0u;
}
// One per inset region part meeting at `v`
inline uint TopoRimEntries(TopoContext ctx, device const MeshTopologyJob &job, uint v) {
    uint entries = 0u;
    for (const auto item : ctx.Src(job).Fan(ctx.SrcVertexDomain(job).Handle(v))) entries += uint(item.y != InvalidOffset && TopoRimHalfedge(ctx, job, item.x));
    return entries;
}
// Return the offset from v's own output to the copy used by the selected face of corner `h` at `v`.
// Copies follow the fan order of v's entering rim halfedges, and a part with no rim halfedge at `v` uses `v` itself.
inline uint TopoRegionCopy(TopoContext ctx, device const MeshTopologyJob &job, uint v, uint h) {
    if (!(ctx.FlagVertices(job)[v] & TopoRegionMeets)) return job.Steps;
    const ConnectivityFan fan = ctx.Src(job).Fan(ctx.SrcVertexDomain(job).Handle(v));
    uint rim = h;
    for (uint step = 0u; !TopoRimHalfedge(ctx, job, rim); ++step) {
        if (step == fan.Count) return 0u;
        rim = ctx.SrcPrev(job, ctx.SrcOpposite(job, rim));
    }
    uint copy = 1u;
    for (const auto item : fan) {
        if (item.x == rim) return copy;
        copy += uint(item.y != InvalidOffset && TopoRimHalfedge(ctx, job, item.x));
    }
    return 0u;
}

inline bool TopoHalfedgeMakesSide(TopoContext ctx, device const MeshTopologyJob &job, uint h) {
    if (job.Op==MeshTopologyOp::ExtrudeRegion) {
        const uint e=ctx.SrcEdge(job,h);
        if (!ctx.SrcSelectedEdge(job,e) || TopoRegionEdgeFaces(ctx,job,e)>=2u) return false;
        const uint face_corner=ctx.EdgeParams(job)[2u*e+1u];
        return h==(face_corner==InvalidOffset ? ctx.SrcEdgeHalfedge(job,e) : face_corner);
    }
    if (!(ctx.FlagHalfedges(job)[h] & TopoSide)) return false;
    return job.Op == MeshTopologyOp::Solidify || TopologyBaseOp(job.Op) != MeshTopologyOp::ExtrudeRegion || ctx.DelOrig(job);
}

inline bool TopoOriginalVertexSelected(TopoContext ctx, device const MeshTopologyJob &job, uint v) {
    const uint flags = ctx.FlagVertices(job)[v];
    switch (TopologyBaseOp(job.Op)) {
        case MeshTopologyOp::ExtrudeVertices: return false;
        case MeshTopologyOp::DissolveVertices:
            return (job.Flags & TopologyFlagListSelects) ? ctx.Scratch()[job.SelectionOffset+v]!=0u : ctx.SrcSelectedVertex(job,v);
        case MeshTopologyOp::Wireframe: return false;
        case MeshTopologyOp::ExtrudeRegion: return ctx.DelOrig(job) && (flags & TopoInRegion) && TopoVertexCopies(ctx, job, v) == 0u;
        case MeshTopologyOp::SplitGeometry: return (flags & TopoInRegion) && !(flags & TopoNeedsCopy);
        case MeshTopologyOp::DuplicateGeometry:
        case MeshTopologyOp::ExtrudeEdges:
        case MeshTopologyOp::ExtrudeFacesIndividual: return false;
        case MeshTopologyOp::KeepSelectedFaces: return true;
        default: return ctx.SrcSelectedVertex(job, v);
    }
}

inline void TopoEmitFace(TopoContext ctx, device const MeshTopologyJob &job, uint fd, uint base, uint count, uint source, bool selected, uint marks = 0u) {
    ctx.FaceMap(job)[fd] = source;
    if (job.FaceMarkOffset != InvalidOffset) ctx.Scratch()[job.FaceMarkOffset + fd] = marks;
    ctx.DstFaceRanges(job)[fd] = packed_uint2(job.DstCornerOffset + base, job.DstCornerOffset + base + count);
    for (uint h = base; h < base + count; ++h) {
        ctx.DstHalfedgeFaces(job)[h] = ctx.DstFaceDomain(job).Handle(fd);
        if (job.CornerAttributes & (MeshAttributeBit_Normal | MeshAttributeBit_Tangent)) ctx.CornerProvenance(job)[h].y = fd;
    }
    const bool hidden=source<job.SrcFaceCount+job.Src2Counts[2] && (!selected || job.Op==MeshTopologyOp::KeepSelectedFaces) && ctx.Selected({ctx.Pc.Source.FaceHiddenSlot,0u},ctx.SrcAddress(job,2u,ctx.SrcFaceDomain(job).Handle(source)));
    ctx.Select({ctx.Pc.Destination.FaceHiddenSlot,0u},ctx.DstAddress(job,2u,ctx.DstFaceDomain(job).Handle(fd)),hidden);
    ctx.SelectDstFace(job, fd, selected && !hidden);
}

// Use face normals on sharp faces, sector normals at discontinuities and vertex normals elsewhere.
// New corners interpolate these normals, never their polar and azimuth angles.
inline float3 TopoDerivedCornerNormal(TopoContext ctx, constant MeshTopologyArenas &arenas, ElementLayers layers, ConnectivityView conn, uint h) {
    const uint face = conn.FaceAddress(conn.HalfedgeFace(h));
    if (BindlessBuffer(uchar,ctx.B, arenas.FaceSharpnessSlot)[face] != 0u) {
        return float3(BindlessBuffer(packed_float3,ctx.B, arenas.BaseFaceNormalSlot)[face]);
    }
    const uint root = CornerSectorRoot(ctx.B, layers.CornerSectors, h);
    if (root != InvalidOffset) return float3(BindlessBuffer(NormalSector,ctx.B, layers.NormalSectors.Slot)[layers.NormalSectors.Offset + root].Normal);
    return float3(BindlessBuffer(packed_float3,ctx.B, arenas.BaseVertexNormalSlot)[conn.VertexAddress(conn.VertexOf(h))]);
}
