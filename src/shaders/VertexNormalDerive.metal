#pragma once
// Derives face, smooth-vertex, and normal-sector shading normals in deterministic corner order.
// Fan items use Blender's corner-angle weighting of unit face normals.
#include "gpu/NormalDeriveEntry.h"
#include "NormalSectorTraversal.metal"
#include "gpu/NormalDerivePushConstants.h"
#include "ElementWorkShared.metal"

struct DeriveContext {
    device const BindlessSet &B;
    constant NormalDerivePushConstants &Pc;

    device packed_float3 *FaceNormals() const { return BindlessBufferMutable(packed_float3, B, Pc.FaceNormalSlot); }
    device packed_float3 *VertexNormals() const { return BindlessBufferMutable(packed_float3, B, Pc.VertexNormalSlot); }

    float3 Position(NormalDeriveEntry entry, uint v) const {
        const uint address = HandleAddress<MeshElementBlockSize>(B, entry.Connectivity.Tables.Vertices, v);
        const uint posed = PoseAttributeIndex(B, Pc.PositionNodesSlot, entry.PositionNamespace, address);
        if (posed != InvalidOffset) return float3(BindlessBuffer(packed_float3, B, Pc.PositionSlot)[posed]);
        float3 position = float3(BindlessBuffer(Vertex, B, entry.VerticesSlot)[address].Position);
        if (entry.Morph.Slot != InvalidSlot) position += float3(BindlessBuffer(MorphTargetVertex, B, entry.Morph.Slot)[LayerEntryIndex(entry.Morph, v, entry.MorphTargetIndex, entry.MorphTargetCount)].PositionDelta);
        return position;
    }

    float3 CornerPosition(NormalDeriveEntry entry, thread const ConnectivityView &conn, uint h) const { return Position(entry, conn.VertexOf(h)); }

    // Returns the corner-angle-weighted face normal, or zero for a degenerate face or corner.
    float3 FanContribution(NormalDeriveEntry entry, thread const ConnectivityView &conn, uint h, float3 position, uint face) const {
        if (face==InvalidOffset) return float3(0);
        const uint address = conn.FaceAddress(face);
        const uint posed = PoseAttributeIndex(B, Pc.FaceNormalNodesSlot, entry.FaceNormalNamespace, address);
        const float3 fn = posed != InvalidOffset ? float3(FaceNormals()[posed]) :
            float3(BindlessBuffer(packed_float3, B, Pc.BaseFaceNormalSlot)[address]);
        if (all(fn == float3(0))) return float3(0);
        const uint2 loop = conn.FaceHalfedges(face);
        const float3 e_prev = CornerPosition(entry, conn, h == loop.x ? loop.y-1u : h-1u) - position;
        const float3 e_next = CornerPosition(entry, conn, h+1u < loop.y ? h+1u : loop.x) - position;
        const float d = length(e_prev) * length(e_next);
        if (d == 0.0f) return float3(0);
        return fn * acos(clamp(dot(e_prev, e_next) / d, -1.0f, 1.0f));
    }

    float3 Control(LimitSamples samples, uint v) const {
        if (samples.Table.Slot != InvalidSlot)
            return float3(BindlessBuffer(Vertex,B,samples.Positions.Slot)[HandleAddress<MeshElementBlockSize>(B,samples.Table,v)].Position);
        return float3(reinterpret_cast<device const packed_float3 *>(BindlessBuffer(uint,B,samples.Positions.Slot)+samples.Positions.Offset)[v]);
    }

    // The two subdominant subdivision modes span the tangent plane. Walk a sector in face order,
    // using Fourier weights on closed fans and a boundary tangent and inward derivative on open ones.
    float3 LimitNormal(LimitSamples samples, thread const ConnectivityView &conn, uint root, uint bound, float3 fallback) const {
        const NormalSectorTraversal sectors{conn,
            BindlessBuffer(uchar,B,Pc.FaceSharpnessSlot), BindlessBuffer(uchar,B,Pc.EdgeSharpnessSlot)};
        const auto across = [&](uint h) {
            if (sectors.Sharp(h)) return InvalidOffset;
            const uint other = conn.Opposite(h);
            if (other == InvalidOffset || conn.HalfedgeFace(other) == InvalidOffset) return InvalidOffset;
            return other;
        };
        uint start = root;
        bool closed = false;
        for (uint i=0; i<bound; ++i) {
            const uint other = across(start);
            if (other == InvalidOffset) break;
            start = conn.Previous(other);
            if (start == root) { closed = true; break; }
        }
        uint n = 0, h = start;
        do {
            ++n;
            h = across(conn.Next(h));
        } while (h != InvalidOffset && h != start && n<bound);
        if (closed ? (h != start || n<3u) : h != InvalidOffset) return fallback;
        const uint2 face = conn.FaceHalfedges(conn.HalfedgeFace(start));
        const bool loop = face.y-face.x == 3u;
        const float frequency = (closed ? 2.f : 1.f)/float(n);
        const float c = cospi(frequency);
        const float lambda = (5.f+c+sqrt((1.f+c)*(9.f+c)))/16.f;
        const float3 center = Control(samples,conn.VertexOf(root));
        const auto offset = [&](uint corner) { return Control(samples,conn.VertexOf(corner))-center; };
        float3 u=0.f, v=0.f;
        h=start;
        for (uint i=0; i<n; ++i) {
            const uint next = conn.Next(h);
            const float3 edge = offset(conn.Previous(h));
            const float3 diagonal = loop ? float3(0.f) : offset(conn.Next(next));
            const float a = float(i)*frequency, b = float(i+1u)*frequency;
            if (closed) {
                u += 4.f*cospi(a)*edge + ((cospi(a)+cospi(b))/(4.f*lambda-1.f))*diagonal;
                v += 4.f*sinpi(a)*edge + ((sinpi(a)+sinpi(b))/(4.f*lambda-1.f))*diagonal;
            } else {
                v += (loop ? 2.f*(1.f-c) : 4.f)*sinpi(a)*edge + (sinpi(a)+sinpi(b))*diagonal;
                if (i+1u == n) {
                    const float3 first = offset(conn.Previous(start)), last = offset(next);
                    u = first-last;
                    if (n==1u) v = first+last;
                    else if (!loop) v -= (first+last)*((1.f+c)*(1.f+2.f*c)/sinpi(frequency));
                    else if (n>2u) v -= (first+last)*sinpi(frequency);
                }
            }
            if (i+1u<n) h = conn.Opposite(next);
        }
        const float3 normal = cross(v,u);
        return dot(normal,normal)>0.f ? normalize(normal) : fallback;
    }

    float3 GatherSectorNormal(NormalDeriveEntry entry, thread const ConnectivityView &conn, uint root, float3 position) const {
        const uint limit = conn.Incoming(conn.VertexOf(root)).y;
        const NormalSectorTraversal sectors{conn,
            BindlessBuffer(uchar, B, Pc.FaceSharpnessSlot), BindlessBuffer(uchar, B, Pc.EdgeSharpnessSlot)};
        float3 n = FanContribution(entry, conn, root, position, conn.HalfedgeFace(root));
        sectors.VisitOthers(root,limit,[&](uint h) { n += FanContribution(entry,conn,h,position,conn.HalfedgeFace(h)); });
        n = NormalizeOrZero(n);
        return entry.Limit.Positions.Slot == InvalidSlot ? n : LimitNormal(entry.Limit,conn,root,limit,n);
    }

    float3 FaceNormal(NormalDeriveEntry entry, thread const ConnectivityView &conn, uint f) const {
        const uint2 range = conn.FaceHalfedges(f);
        const float3 origin = CornerPosition(entry, conn, range.x);
        float3 n = float3(0);
        float3 previous = CornerPosition(entry, conn, range.x + 1u) - origin;
        for (uint h = range.x + 2u; h < range.y; ++h) {
            const float3 next = CornerPosition(entry, conn, h) - origin;
            n += cross(previous, next);
            previous = next;
        }
        return NormalizeOrZero(n);
    }
};

// The handle a lane derives and its arena address, from the entry's work or a tile of one of its blocks.
// Both are InvalidOffset when the lane has no element.
inline uint2 DeriveElement(const DeriveContext ctx, NormalDeriveEntry entry, uint2 tile, uint ordinal, bool faces) {
    device const BindlessSet &b = ctx.B;
    const ElementWork work = faces ? entry.FacesWork : entry.VerticesWork;
    if (work.Storage.Slot == InvalidSlot) {
        const MeshElementBlock block = BindlessBuffer(MeshElementBlock, b, faces ? entry.FaceBlocksSlot : entry.VertexBlocksSlot)[tile.y];
        if (!SlotLive(block, ordinal)) return uint2(InvalidOffset);
        return uint2(block.Local * MeshElementBlockSize + ordinal, tile.y * MeshElementBlockSize + ordinal);
    }
    const uint i = tile.y * 256u + ordinal;
    const uint handle = i < (faces ? entry.FaceWorkCount : entry.VertexWorkCount) ? WorkGroupElement(b, work, i) : InvalidOffset;
    const SlotOffset table = faces ? entry.Connectivity.Tables.Faces : entry.Connectivity.Tables.Vertices;
    return handle == InvalidOffset ? uint2(InvalidOffset) : uint2(handle, HandleAddress<MeshElementBlockSize>(b, table, handle));
}

kernel void VertexNormalDeriveKernel(
    uint local_id [[thread_position_in_threadgroup]],
    uint group_id [[threadgroup_position_in_grid]],
    device const BindlessSet &bindless [[buffer(BufferIndex_Bindless)]],
    constant NormalDerivePushConstants &pc [[buffer(BufferIndex_PushConstants)]]
) {
    const DeriveContext ctx{bindless, pc};
    const uint2 tile = uint2(BindlessBuffer(packed_uint2, bindless, pc.TileMapSlot)[pc.FirstTile + group_id]);
    const NormalDeriveEntry entry = BindlessBuffer(NormalDeriveEntry, bindless, pc.EntriesSlot)[tile.x];
    const ConnectivityView conn{bindless, entry.Connectivity};
    if (pc.Phase == 0u) {
        const uint2 face = DeriveElement(ctx, entry, tile, local_id, true);
        if (face.x == InvalidOffset) return;
        ctx.FaceNormals()[entry.FaceNormalNamespace == InvalidOffset ? face.y : PoseAttributeIndex(bindless, pc.FaceNormalNodesSlot, entry.FaceNormalNamespace, face.y)] = packed_float3(ctx.FaceNormal(entry, conn, face.x));
        return;
    }
    const uint pair_lane = local_id & 1u;
    for (uint segment = 0u; segment < 2u; ++segment) {
        const uint ordinal = segment * 128u + local_id / 2u;
        const uint2 element = DeriveElement(ctx, entry, tile, ordinal, false);
        const bool active = element.x != InvalidOffset;
        const uint2 fan = active ? conn.Incoming(element.x) : uint2(0);
        const float3 position = active ? ctx.Position(entry,element.x) : float3(0);
        const uint rounds = simd_max((fan.y + 1u) / 2u);
        float3 normal = float3(0);
        for (uint round = 0u; round < rounds; ++round) {
            const uint index = round * 2u + pair_lane;
            float3 contribution = float3(0);
            if (index < fan.y) {
                const uint2 item = conn.FanItem(fan.x + index);
                const uint h = item.x;
                contribution = ctx.FanContribution(entry,conn,h,position,item.y);
                if (item.y!=InvalidOffset && CornerSectorRoot(bindless, entry.CornerSectors, h) == h) {
                    const packed_float3 sector = packed_float3(ctx.GatherSectorNormal(entry,conn,h,position));
                    if (entry.SectorNamespace != InvalidOffset) {
                        BindlessBufferMutable(packed_float3, bindless, pc.PosedSectorValuesSlot)[PoseAttributeIndex(bindless, pc.PosedSectorNodesSlot, entry.SectorNamespace, conn.HalfedgeAddress(h))] = sector;
                    } else BindlessBufferMutable(NormalSector, bindless, entry.NormalSectors.Slot)[entry.NormalSectors.Offset + h].Normal = sector;
                }
            }
            const float3 pair = contribution + simd_shuffle_xor(contribution,1u);
            if (pair_lane == 0u) normal += pair;
        }
        if (active && pair_lane == 0u) {
            normal = NormalizeOrZero(normal);
            if (entry.Limit.Positions.Slot != InvalidSlot && fan.y) {
                const uint2 first = conn.FanItem(fan.x);
                if (first.y != InvalidOffset) normal = ctx.LimitNormal(entry.Limit,conn,first.x,fan.y,normal);
            }
            ctx.VertexNormals()[entry.VertexNormalNamespace == InvalidOffset ? element.y : PoseAttributeIndex(bindless, pc.VertexNormalNodesSlot, entry.VertexNormalNamespace, element.y)] = packed_float3(normal);
        }
    }
}
