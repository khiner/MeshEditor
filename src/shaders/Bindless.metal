#pragma once
#include "TRSUtils.metal"
#include "TileJob.metal"
#include "gpu/BindlessBindings.h"
#include "gpu/BoneDeformVertex.h"
#include "gpu/BoundsEntry.h"
#include "gpu/DrawData.h"
#include "gpu/Hash.h"
#include "gpu/InstanceRecord.h"
#include "gpu/LightRecord.h"
#include "gpu/MeshElementBlock.h"
#include "gpu/MeshElementSet.h"
#include "gpu/MeshRecord.h"
#include "gpu/MeshletInstanceFlag.h"
#include "gpu/MorphTargetVertex.h"
#include "gpu/NamedAttributeRef.h"
#include "gpu/NormalSector.h"
#include "gpu/OpPoint.h"
#include "gpu/PBRMaterial.h"
#include "gpu/PosedIndex.h"
#include "gpu/SceneViewUBO.h"
#include "gpu/Vertex.h"
#include "gpu/ViewportTheme.h"
#include "gpu/WorkspaceLights.h"

#define SCENE_ARGS device const BindlessSet &bindless [[buffer(BufferIndex_Bindless)]], constant SceneViewUBO &view [[buffer(BufferIndex_SceneView)]], constant ViewportThemeUbo &theme [[buffer(BufferIndex_ViewportTheme)]], constant WorkspaceLights &workspace [[buffer(BufferIndex_WorkspaceLights)]]

constant uint STATE_SELECTED = 1u << 0;
constant uint STATE_ACTIVE = 1u << 1;
// Preserve hidden instance slots across visibility changes.
constant uint STATE_HIDDEN = 1u << 2;

inline device atomic_uint *AtomicWord(device uint *word) { return reinterpret_cast<device atomic_uint *>(word); }
inline bool MaskBit(device const uint *words, uint i) { return (words[i / 32u] >> (i % 32u)) & 1u; }
// An element layer's bit, or false for an absent layer.
inline bool LayerBit(device const BindlessSet &b, SlotOffset layer, uint i) { return layer.Slot != InvalidSlot && MaskBit(BindlessBuffer(uint, b, layer.Slot), layer.Offset + i); }
// Sets or clears bit i atomically, since neighboring bits share its word.
inline void WriteMaskBit(device uint *words, uint i, bool value) {
    device atomic_uint *word = AtomicWord(words + i / 32u);
    const uint mask = 1u << (i % 32u);
    if (value) atomic_fetch_or_explicit(word, mask, memory_order_relaxed);
    else atomic_fetch_and_explicit(word, ~mask, memory_order_relaxed);
}
// Return the first failing index for a predicate true on a prefix or count if all pass.
template<typename Before> inline uint PartitionPoint(uint count, Before before) {
    uint low = 0u, high = count;
    while (low < high) {
        const uint mid = (low + high) / 2u;
        if (before(mid)) low = mid + 1u;
        else high = mid;
    }
    return low;
}
// Open-address a power-of-two table with InvalidOffset in the first word of free slots.
struct KeyTable {
    device uint *Slots;
    uint Mask;
    device uint *Slot(uint s) const { return Slots + KeyTableWords * s; }
    // Claims the first free slot along the probe from `start` for the key, writing the key's second word after the claim.
    device uint *Claim(uint2 key, uint start) const {
        for (uint s = start & Mask;; s = (s + 1u) & Mask) {
            device uint *slot = Slot(s);
            uint expected = InvalidOffset;
            if (atomic_compare_exchange_weak_explicit(AtomicWord(slot), &expected, key.x, memory_order_relaxed, memory_order_relaxed)) {
                slot[1] = key.y;
                return slot;
            }
        }
    }
    // After all key writes, probe from start to the first match or return null at the first free slot.
    device uint *Find(uint2 key, uint start) const {
        for (uint s = start & Mask;; s = (s + 1u) & Mask) {
            device uint *slot = Slot(s);
            if (slot[0] == InvalidOffset) return nullptr;
            if (slot[0] == key.x && slot[1] == key.y) return slot;
        }
    }
};

// Use scratch word offsets and reserve word zero for chain errors.
struct JobRuns {
    device uint *Words;
    template<typename T = uint> device T *Run(uint offset) const { return reinterpret_cast<device T *>(Words + offset); }
    // Marks the chain's error word, which fails its submit.
    void Fail() const { atomic_store_explicit(AtomicWord(Words), 1u, memory_order_relaxed); }
};
inline JobRuns ScratchOf(device const BindlessSet &b, constant JobTablePushConstants &table) { return {BindlessBufferMutable(uint, b, table.Jobs.Slot)}; }
template<typename Job> inline constant Job &TileJobOf(constant Job *jobs, device const BindlessSet &b, constant JobTablePushConstants &pc, uint group, thread uint &tile) {
    return jobs[TileJob(BindlessBuffer(uint, b, pc.Tiles.Slot) + pc.Tiles.Offset, group, tile)];
}
template<typename Job> inline constant Job &TileJobOf(constant Job *jobs, device const BindlessSet &b, constant JobTablePushConstants &pc, uint3 group, thread uint &tile) { return TileJobOf(jobs, b, pc, group.x, tile); }
template<typename Record> struct TableJobContext {
    JobRuns Storage;
    uint Offset;
    TableJobContext(device const BindlessSet &b, SlotOffset record) : Storage{BindlessBufferMutable(uint, b, record.Slot)}, Offset(record.Offset) {}
    device const Record &Job() const { return *reinterpret_cast<device const Record *>(Storage.Words + Offset); }
    template<typename T> device T *Run(uint offset) const { return Storage.Run<T>(offset); }
    void Fail() const { Storage.Fail(); }
    operator JobRuns() const { return Storage; }
};

template<uint BlockSize, typename SetT> inline uint HandleAddress(device const SetT &b, SlotOffset table, uint handle) {
    return Resolve<BlockSize>(BindlessBuffer(uint, b, table.Slot) + table.Offset, handle);
}
// Return the first table entry or null for a missing set.
template<typename SetT> inline device const uint *SetTable(device const SetT &b, SetArenaSlots arena, uint set) {
    return set == InvalidOffset ? nullptr : BindlessBuffer(uint, b, arena.Table) + BindlessBuffer(MeshElementSet, b, arena.Sets)[set].First;
}
// Return the arena address of a live render handle, or InvalidOffset.
template<typename SetT> inline uint LiveAddress(device const SetT &b, SetArenaSlots arena, uint set, uint handle) {
    const MeshElementSet header = BindlessBuffer(MeshElementSet, b, arena.Sets)[set];
    if (handle / RenderBlockSize >= header.BlockCount) return InvalidOffset;
    const uint block = BindlessBuffer(uint, b, arena.Table)[header.First + handle / RenderBlockSize], slot = handle % RenderBlockSize;
    return block != InvalidOffset && SlotLive(BindlessBuffer(MeshElementBlock, b, arena.Blocks)[block], slot) ? block * RenderBlockSize + slot : InvalidOffset;
}
template<typename T> struct ElementValues {
    device T *Values;
    device const uint *Table;
    uint Address(uint handle) const { return Resolve<MeshElementBlockSize>(Table, handle); }
    device T &operator[](uint handle) const { return Values[Address(handle)]; }
};
template<typename T> inline ElementValues<const T> ReadElements(device const BindlessSet &b, uint values_slot, SlotOffset table) {
    return {BindlessBuffer(T, b, values_slot), BindlessBuffer(uint, b, table.Slot) + table.Offset};
}
template<typename T> inline ElementValues<T> WriteElements(device const BindlessSet &b, uint values_slot, SlotOffset table) {
    return {BindlessBufferMutable(T, b, values_slot), BindlessBuffer(uint, b, table.Slot) + table.Offset};
}

// Resolve handles through consecutive layer entries per block.
inline uint LayerEntryIndex(SlotOffset layer, uint handle, uint entry, uint entries) {
    return layer.Offset + (handle / MeshElementBlockSize * entries + entry) * MeshElementBlockSize + handle % MeshElementBlockSize;
}
inline float3 ShapePosition(device const BindlessSet &b, ShapeDestination shape, uint handle, float3 base) {
    if (!shape.Count) return base;
    const uint index = LayerEntryIndex(shape.Morph, handle, shape.Layer, shape.Count);
    return base + float3(BindlessBuffer(MorphTargetVertex, b, shape.Morph.Slot)[index].PositionDelta);
}
inline uint4 ReadNamedAttribute(device const BindlessSet &b, NamedAttributeRef attribute, AttributeType type, uint handle) {
    const uint index = attribute.Offset + handle;
    device const uint *words = BindlessBuffer(uint, b, attribute.ValuesSlot);
    if (type == AttributeType::Bool) return uint4(MaskBit(words, index) ? 1u : 0u, 0u, 0u, 0u);
    const uint n = AttributeComponents(type);
    uint4 value = uint4(0u);
    for (uint c = 0u; c < n; ++c) value[c] = words[index * n + c];
    return value;
}
inline void WriteNamedAttribute(device const BindlessSet &b, NamedAttributeRef attribute, AttributeType type, uint handle, uint4 value) {
    const uint index = attribute.Offset + handle;
    device uint *words = BindlessBufferMutable(uint, b, attribute.ValuesSlot);
    if (type == AttributeType::Bool) {
        WriteMaskBit(words, index, value.x != 0u);
        return;
    }
    const uint n = AttributeComponents(type);
    for (uint c = 0u; c < n; ++c) words[index * n + c] = value[c];
}

// Return InvalidOffset for a missing sector root or root table.
inline uint CornerSectorRoot(device const BindlessSet &b, SlotOffset sectors, uint h) {
    return sectors.Slot != InvalidSlot ? BindlessBuffer(uint, b, sectors.Slot)[sectors.Offset + h] : InvalidOffset;
}

inline uint TriangleCornerHandle(device const BindlessSet &b, uint slot, ConnectivityRef connectivity, uint first, uint corner) {
    return BindlessBuffer(packed_uint3, b, slot)[HandleAddress<MeshElementBlockSize>(b, connectivity.Tables.Triangles, first + corner / 3u)][corner % 3u];
}
inline uint TriangleFaceHandle(device const BindlessSet &b, ConnectivityRef connectivity, uint slot, uint triangle) {
    const uint h = BindlessBuffer(packed_uint3, b, slot)[HandleAddress<MeshElementBlockSize>(b, connectivity.Tables.Triangles, triangle)].x;
    return BindlessBuffer(uint, b, connectivity.HalfedgeFacesSlot)[HandleAddress<MeshElementBlockSize>(b, connectivity.Tables.Halfedges, h)];
}

// Combine mesh flags and selection-based Silhouette, restricting primary-only flags to the primary instance.
inline uint InstanceFlags(uint mesh_flags, uint primary_edit_instance, uint instance_slot, uint instance_state) {
    const uint primary_only = uint(MeshletInstanceFlag::ElementSelection) | uint(MeshletInstanceFlag::EditOverlay);
    const bool primary = primary_edit_instance == instance_slot;
    const bool silhouette = (instance_state & STATE_SELECTED) != 0u && !primary &&
        (mesh_flags & uint(MeshletInstanceFlag::SilhouetteEligible)) != 0u;
    return (primary ? mesh_flags : mesh_flags & ~primary_only) | (silhouette ? uint(MeshletInstanceFlag::Silhouette) : 0u);
}

// Absent selection uses InvalidSlot because zero is a valid buffer slot.
constant EditSelectionStorage NoEditSelection{{InvalidSlot, 0u}, {InvalidSlot, 0u}, {InvalidSlot, 0u}, {InvalidSlot, 0u}, InvalidSlot, InvalidSlot, InvalidSlot};

// The mesh's primary edit instance draws its element selection, and every instance does when it has none.
inline DrawData ComposeDraw(MeshRecord mesh, InstanceRecord instance, uint instance_slot, uint topology = 0u) {
    const MeshDisplay display = mesh.Display;
    const bool selection = display.PrimaryEditInstanceIndex == InvalidOffset || display.PrimaryEditInstanceIndex == instance_slot;
    const bool faces = topology == 0u && mesh.TriangleSlot != InvalidSlot;
    const ElementLayers layers = mesh.Layers;
    const SlotOffset absent{InvalidSlot, 0u};
    return DrawData{
        .VertexSlot = mesh.VertexSlot,
        .IndexSlotOffset = mesh.IndexSlotOffset,
        .FirstInstance = instance_slot,
        .TriangleSlot = faces ? mesh.TriangleSlot : InvalidSlot,
        .CornerClassMode = mesh.CornerClassMode,
        .CustomNormals = faces ? layers.CustomNormals : absent,
        .SharpFaces = layers.SharpFaces,
        .SharpEdges = layers.SharpEdges,
        .AttributeRow = instance.Mesh,
        .Connectivity = mesh.Connectivity,
        .FaceCount = mesh.FaceCount,
        .Selection = selection ? display.Selection : NoEditSelection,
        .SkinGroups = instance.ArmatureDeformOffset == InvalidOffset ? 0u : display.SkinGroups,
        .ArmatureDeformOffset = instance.ArmatureDeformOffset,
        .MorphWeightsOffset = instance.MorphWeightsOffset,
        .MorphTargetCount = display.MorphTargetCount,
        .MorphShadingAuthored = mesh.MorphShadingAuthored != 0u && instance.MorphWeightsOffset != InvalidOffset ? 1u : 0u,
        .SkinShadingAuthored = mesh.SkinShadingAuthored,
        .FirstPositionBlock = instance.FirstPositionBlock,
        .FirstNormalBlock = instance.FirstNormalBlock,
        .FirstMorphNormalBlock = instance.FirstMorphNormalBlock,
        .InstanceMaterialOffset = instance.MaterialOffset,
        .PrimitiveMaterialOffset = mesh.PrimitiveMaterialOffset,
        .ElementPrimitives = faces ? layers.FacePrimitives : layers.VertexPrimitives,
        .Skin = layers.Skin,
        .Morph = layers.Morph,
        .CornerSectors = layers.CornerSectors,
        .NormalSectors = layers.NormalSectors,
        .PointData = mesh.PointData,
    };
}

constant OpAttributeRef NoAttribute{{InvalidSlot, 0u}, OpElement::Own};
inline bool Held(OpAttributeRef attribute) { return attribute.Values.ValuesSlot != InvalidSlot; }
// A draw's color and opacity attributes, which read one where absent.
struct ColorRefs {
    OpAttributeRef Color, Opacity;
};

// Provides resources outside an entry point's explicit parameters because MSL has no global resource bindings.
template<typename SetT>
struct SceneT {
    device const SetT &B;
    constant SceneViewUBO &View;
    constant ViewportThemeUbo &Theme;
    constant WorkspaceLights &Workspace;

    // Projection matrices use Metal's positive-Y-up clip space.
    float4x4 ViewProj() const { return View.ViewProj.Unpack(); }

    device const Vertex *Vertices(uint slot) const { return BindlessBuffer(Vertex, B, slot); }
    Affine Model(uint instance) const { return BindlessBuffer(Affine, B, View.ModelSlot)[instance]; }
    device const uint *Indices(uint slot) const { return BindlessBuffer(uint, B, slot); }
    device const uint *FaceTriangles(uint slot) const { return BindlessBuffer(uint, B, slot); }
    device const BoundsEntry *BoundsEntries(uint slot) const { return BindlessBuffer(BoundsEntry, B, slot); }
    device const MeshRecord *MeshRecords(uint slot) const { return BindlessBuffer(MeshRecord, B, slot); }
    device const uchar *InstanceStates(uint slot) const { return BindlessBuffer(uchar, B, slot); }
    device const BoneDeformVertex *BoneDeforms(uint slot) const { return BindlessBuffer(BoneDeformVertex, B, slot); }
    device const mat4 *ArmatureDeforms(uint slot) const { return BindlessBuffer(mat4, B, slot); }
    device const MorphTargetVertex *MorphTargets(uint slot) const { return BindlessBuffer(MorphTargetVertex, B, slot); }
    device const float *MorphWeights(uint slot) const { return BindlessBuffer(float, B, slot); }
    // A group contains either a dense bitset or sorted half-open interval boundaries.
    bool Includes(uint group, uint slot) const {
        if (!group) return true;
        if (group == InvalidOffset || slot == InvalidOffset) return false;
        device const uint *words = &BindlessBuffer(uint, B, View.InstanceLinkSlot)[group];
        const uint count = *words++;
        if (!count) return (words[slot >> 5] & (1u << (slot & 31u))) != 0u;
        uint lo = 0, hi = count >> 1;
        while (lo < hi) {
            const uint m = (lo + hi) / 2;
            if (words[m] <= slot) lo = m + 1;
            else hi = m;
        }
        return ((lo ^ count) & 1u) != 0u;
    }
    device const PBRMaterial *Materials(uint slot) const { return BindlessBuffer(PBRMaterial, B, slot); }
    uint SlotMaterial(uint mesh_offset, uint instance_offset, uint slot) const {
        if (instance_offset != InvalidOffset) return BindlessBuffer(uint, B, View.InstanceMaterialSlot)[instance_offset + slot];
        if (mesh_offset == InvalidOffset) return 0u;
        return BindlessBuffer(uint, B, View.PrimitiveMaterialSlot)[mesh_offset + slot];
    }
    uint VertexAddress(DrawData draw, uint v) const { return HandleAddress<MeshElementBlockSize>(B, draw.Connectivity.Tables.Vertices, v); }
    uint CornerAddress(DrawData draw, uint h) const { return HandleAddress<MeshElementBlockSize>(B, draw.Connectivity.Tables.Halfedges, h); }
    uint EdgeAddress(DrawData draw, uint e) const { return HandleAddress<MeshElementBlockSize>(B, draw.Connectivity.Tables.Edges, e); }
    uint FaceAddress(DrawData draw, uint f) const { return HandleAddress<MeshElementBlockSize>(B, draw.Connectivity.Tables.Faces, f); }
    uint ElementPrimitive(SlotOffset primitives, uint handle) const { return primitives.Slot == InvalidSlot ? 0u : BindlessBuffer(uint, B, primitives.Slot)[primitives.Offset + handle]; }
    uint CornerVertex(DrawData draw, uint corner) const {
        return Indices(draw.IndexSlotOffset.Slot)[CornerAddress(draw, corner)];
    }
    uint ExtrasVertex(DrawData draw, uint index) const {
        return Indices(draw.IndexSlotOffset.Slot)[draw.IndexSlotOffset.Offset + index];
    }
    uint CornerFace(DrawData draw, uint corner) const {
        return BindlessBuffer(uint, B, draw.Connectivity.HalfedgeFacesSlot)[CornerAddress(draw, corner)];
    }
    uint TriangleFace(DrawData draw, uint triangle) const {
        return TriangleFaceHandle(B, draw.Connectivity, draw.TriangleSlot, triangle);
    }
    OpAttributeRef MeshAttribute(DrawData draw, uint column) const { return BindlessBuffer(OpAttributeRef, B, View.AttributeRowSlot)[draw.AttributeRow * View.AttributeColumns + column]; }
    // Index an attribute's values by a corner, or by a point or line draw's vertex.
    uint AttributeIndex(DrawData draw, OpAttributeRef attribute, uint handle) const {
        const bool at_vertex = attribute.Element == OpElement::Vertices && draw.TriangleSlot != InvalidSlot;
        return attribute.Values.Offset + (at_vertex ? CornerVertex(draw, handle) : attribute.Element == OpElement::Face ? CornerFace(draw, handle) : handle);
    }
    // Texture coordinates store V up and images start at the top row.
    float2 ImageUv(DrawData draw, OpAttributeRef uvs, uint corner) const {
        const float2 uv = float2(BindlessBuffer(packed_float2, B, uvs.Values.ValuesSlot)[AttributeIndex(draw, uvs, corner)]);
        return float2(uv.x, 1.0f - uv.y);
    }
    // Point and line draws read only vertex values.
    OpAttributeRef ColorAttribute(DrawData draw, uint column) const {
        auto attribute = MeshAttribute(draw, column);
        if (draw.TriangleSlot == InvalidSlot && attribute.Element != OpElement::Vertices) attribute.Values.ValuesSlot = InvalidSlot;
        return attribute;
    }
    ColorRefs ColorsOf(DrawData draw) const { return {ColorAttribute(draw, ColorColumn), ColorAttribute(draw, OpacityColumn)}; }
    float3 ColorAt(DrawData draw, OpAttributeRef colors, uint handle) const { return Held(colors) ? float3(BindlessBuffer(packed_float3, B, colors.Values.ValuesSlot)[AttributeIndex(draw, colors, handle)]) : float3(1.0f); }
    float OpacityAt(DrawData draw, OpAttributeRef opacities, uint handle) const { return Held(opacities) ? BindlessBuffer(float, B, opacities.Values.ValuesSlot)[AttributeIndex(draw, opacities, handle)] : 1.0f; }
    float4 ColorAt(DrawData draw, ColorRefs colors, uint handle) const { return float4(ColorAt(draw, colors.Color, handle), OpacityAt(draw, colors.Opacity, handle)); }
    float4 TangentAt(DrawData draw, OpAttributeRef tangents, uint corner) const { return Held(tangents) ? float4(BindlessBuffer(packed_float4, B, tangents.Values.ValuesSlot)[AttributeIndex(draw, tangents, corner)]) : float4(0.0f); }

    float3 PosedPosition(uint first_block, uint address) const {
        return float3(BindlessBuffer(packed_float3, B, View.PosedPositionSlot)[PosedIndex(Indices(View.VertexPlacesSlot), first_block, address)]);
    }
    // Pass the slot of the places in the address's element domain.
    float3 PosedNormal(uint places_slot, uint first_block, uint address) const {
        return float3(BindlessBuffer(packed_float3, B, View.PosedNormalSlot)[PosedIndex(Indices(places_slot), first_block, address)]);
    }

    float4 SampleTex(uint slot, float2 uv) const { return B.Sampler[slot].Texture.sample(B.Sampler[slot].Sampler, uv); }
    float4 SampleTexLod(uint slot, float2 uv, float lod) const { return B.Sampler[slot].Texture.sample(B.Sampler[slot].Sampler, uv, level(lod)); }
    texture2d<float> ImageView(TextureInfo tex) const { return B.Texture[tex.Slot].Views[(uint(tex.Sampling) & SamplingSrgb) != 0u ? 1 : 0]; }
    sampler ImageSampler(TextureInfo tex) const { return B.Samplers[uint(tex.Sampling) & 0xffu]; }
    float4 SampleImage(TextureInfo tex, float2 uv) const { return ImageView(tex).sample(ImageSampler(tex), uv); }
    float4 SampleImageGrad(TextureInfo tex, float2 uv, float2 dx, float2 dy) const { return ImageView(tex).sample(ImageSampler(tex), uv, gradient2d(dx, dy)); }
    float4 SampleImageLod(TextureInfo tex, float2 uv, float lod) const { return ImageView(tex).sample(ImageSampler(tex), uv, level(lod)); }
    float4 FetchTex(uint slot, int2 px, uint lod) const { return B.Sampler[slot].Texture.read(uint2(px), lod); }
    uint2 TexSize(uint slot, uint lod) const { return uint2(B.Sampler[slot].Texture.get_width(lod), B.Sampler[slot].Texture.get_height(lod)); }
    float4 SampleCube(uint slot, float3 dir) const { return B.CubeSampler[slot].Texture.sample(B.CubeSampler[slot].Sampler, dir); }
    float4 SampleCubeLod(uint slot, float3 dir, float lod) const { return B.CubeSampler[slot].Texture.sample(B.CubeSampler[slot].Sampler, dir, level(lod)); }

    device const InstanceRecord *InstanceRecords(uint slot) const { return BindlessBuffer(InstanceRecord, B, slot); }

    DrawData InstanceDraw(uint slot) const {
        const InstanceRecord instance = InstanceRecords(View.InstanceRecordSlot)[slot];
        return ComposeDraw(MeshRecords(View.MeshRecordSlot)[instance.Mesh], instance, slot);
    }
    // Use the first instance's mesh and pose with the mesh's edit selection.
    DrawData BoundsDraw(BoundsEntry entry) const {
        DrawData draw = InstanceDraw(entry.FirstInstance);
        draw.Selection = entry.Selection;
        return draw;
    }

    // Mesh-local position at a vertex's arena address: the pose pre-pass's current-pose position when the draw has one.
    float3 LocalPositionAt(DrawData draw, uint address) const {
        return draw.FirstPositionBlock != InvalidOffset ? PosedPosition(draw.FirstPositionBlock, address) :
                                                          float3(Vertices(draw.VertexSlot)[address].Position);
    }
    float3 GetLocalPosition(DrawData draw, uint v) const { return LocalPositionAt(draw, VertexAddress(draw, v)); }

    float3 GetVertexNormal(DrawData draw, uint v) const {
        const uint address = VertexAddress(draw, v);
        return draw.FirstNormalBlock != InvalidOffset ? PosedNormal(View.VertexPlacesSlot, draw.FirstNormalBlock, address) :
                                                        float3(BindlessBuffer(packed_float3, B, View.BaseVertexNormalSlot)[address]);
    }

    float3 GetFaceNormal(DrawData draw, uint face) const {
        const uint address = FaceAddress(draw, face);
        return draw.FirstNormalBlock != InvalidOffset ? PosedNormal(View.FacePlacesSlot, draw.FirstNormalBlock, address) :
                                                        float3(BindlessBuffer(packed_float3, B, View.BaseFaceNormalSlot)[address]);
    }

    // A pick id is an element's arena address plus one, unique across records, and zero means no hit.
    uint FacePickId(DrawData draw, uint face) const { return face == InvalidOffset ? 0u : FaceAddress(draw, face) + 1u; }
    uint ElementPickId(DrawData draw, bool lines, uint element) const { return (lines ? EdgeAddress(draw, element) : VertexAddress(draw, element)) + 1u; }

    uint InstanceState(DrawData draw) const {
        return uint(InstanceStates(View.InstanceStateSlot)[draw.FirstInstance]);
    }

    float4 ObjectSelectionColor(uint instance_state, float4 unselected) const {
        if ((instance_state & STATE_SELECTED) == 0u) return unselected;
        const bool is_active = (instance_state & STATE_ACTIVE) != 0u;
        return float4(is_active ? float3(Theme.Colors.ObjectActive) : float3(Theme.Colors.ObjectSelected), 1.0f);
    }
};

using Scene = SceneT<BindlessSet>;
using SceneImageWrite = SceneT<BindlessSetImageWrite>;

inline float3 NormalizeOrZero(float3 n) {
    const float len = length(n);
    return len > 0.0f ? n / len : float3(0.0f);
}
// Round each component once per direction for bitwise consistency across kernels.
inline float3 PlaceVertex(float3 base, float3 first, float a, float3 second, float b) { return fma(second, float3(b), fma(first, float3(a), base)); }
