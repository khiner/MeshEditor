#include "ConnectivityRead.metal"
#include "EditTransform.metal"
#include "ElementWorkShared.metal"
#include "OpCall.metal"
#include "gpu/PointGeometry.h"
#include "gpu/VertexPositionEditPushConstants.h"

inline uint EditVertexAddress(device const BindlessSet &b, constant VertexPositionEditPushConstants &pc, uint v) { return HandleAddress<MeshElementBlockSize>(b, pc.Connectivity.Tables.Vertices, v); }
inline float3 EditPosition(device const BindlessSet &b, constant VertexPositionEditPushConstants &pc, uint v) {
    const float3 p = BindlessBuffer(Vertex, b, pc.VertexSlot)[EditVertexAddress(b, pc, v)].Position;
    return ShapePosition(b, pc.Shape, v, p);
}
inline float3 EditFaceNormal(device const BindlessSet &b, constant VertexPositionEditPushConstants &pc, uint f) { return float3(BindlessBuffer(packed_float3, b, pc.FaceNormalSlot)[HandleAddress<MeshElementBlockSize>(b, pc.Connectivity.Tables.Faces, f)]); }
inline float3 EditVertexNormal(device const BindlessSet &b, constant VertexPositionEditPushConstants &pc, uint v) { return float3(BindlessBuffer(packed_float3, b, pc.VertexNormalSlot)[EditVertexAddress(b, pc, v)]); }
// Read the per-vertex Input attribute or use the constant factor when absent.
inline float4 EditInput(device const BindlessSet &b, constant VertexPositionEditPushConstants &pc, uint v) {
    if (pc.Input.ValuesSlot == InvalidSlot) return float4(pc.Factor);
    return as_type<float4>(ReadNamedAttribute(b, pc.Input, pc.Operation == PositionEditOp::Attribute || pc.Operation == PositionEditOp::Place ? AttributeType::Vec3 : AttributeType::Float, v));
}

inline float3 SnapSymmetryPosition(uint i,uint v,float3 before,device const BindlessSet &b,constant VertexPositionEditPushConstants &pc) {
    const uint partner=BindlessBuffer(uint,b,pc.Parameters.Slot)[pc.Parameters.Offset+i];
    const uint axis=ctz(pc.Axes);
    float3 position=before;
    if (partner==v) position[axis]=0.f;
    else {
        const float3 other=EditPosition(b,pc,partner);
        bool primary=position[axis]>other[axis] || (position[axis]==other[axis] && v<partner);
        if (pc.Flags & PositionEditSymmetryNegative) primary=!primary;
        const float3 source=primary ? position : other;
        float3 mirrored=primary ? other : position; mirrored[axis]=-mirrored[axis];
        position=mix(source,mirrored,pc.Factor);
        if (!primary) position[axis]=-position[axis];
    }
    return position;
}

inline float3 SmoothPosition(uint v,float3 before,float factor,device const BindlessSet &b,constant VertexPositionEditPushConstants &pc) {
    // Match Blender bmo_smooth_vert_exec by averaging neighbors before any writes, including unselected endpoints.
    const ConnectivityView topology{b, pc.Connectivity};
    float3 sum = 0.f;
    uint count = 0u;
    topology.ForEachIncidentEdge(v, [&](uint edge) {
        sum += EditPosition(b, pc, topology.OtherEnd(topology.EdgeHalfedge(edge), v));
        ++count;
    });
    float3 position = count ? before + factor * (sum / float(count) - before) : before;
    for (uint axis = 0u; axis < 3u; ++axis)
        if (!(pc.Axes & (1u << axis))) position[axis] = before[axis];
    return position;
}

inline float3 ShrinkFattenPosition(uint v,float3 before,float factor,device const BindlessSet &b,constant VertexPositionEditPushConstants &pc) {
    // Follows Blender's VertsToTransData and BM_vert_calc_shell_factor_ex.
    const ConnectivityView topology{b, pc.Connectivity};
    float3 normal = EditVertexNormal(b, pc, v);
    if (all(normal == float3(0.f))) normal = NormalizeOrZero(before);
    const auto angle = [&](uint h, uint face) {
        const uint2 loop = topology.FaceHalfedges(face);
        const uint prev = h == loop.x ? loop.y - 1u : h - 1u, next = h + 1u == loop.y ? loop.x : h + 1u;
        const float3 a = NormalizeOrZero(EditPosition(b, pc, topology.VertexOf(prev)) - before);
        const float3 z = NormalizeOrZero(EditPosition(b, pc, topology.VertexOf(next)) - before);
        return acos(clamp(dot(a, z), -1.f, 1.f));
    };
    const auto is_selected = [&](uint face) { return WorkRank(b, pc.Faces, face) != InvalidOffset; };
    if (pc.Flags & PositionEditSelectedFaceNormals) {
        float3 sum = 0.f;
        uint count = 0u;
        for (const auto item : topology.Fan(v)) if (is_selected(item.y)) {
            sum += EditFaceNormal(b, pc, item.y) * angle(item.x, item.y);
            ++count;
        }
        if (count) normal = NormalizeOrZero(sum);
    }
    float shell = 1.f;
    if (pc.Flags & PositionEditEvenOffset) {
        float2 sum = 0.f, weight = 0.f;
        uint count_selected = 0u;
        for (const auto item : topology.Fan(v)) {
            const float cosine = abs(dot(normal, EditFaceNormal(b, pc, item.y)));
            const float factor = cosine < 1e-8f ? 1.f : 1.f / cosine;
            const float a = angle(item.x, item.y);
            sum.x += factor * a;
            weight.x += a;
            if (is_selected(item.y)) {
                sum.y += factor * a;
                weight.y += a;
                ++count_selected;
            }
        }
        const uint at = count_selected ? 1u : 0u;
        if (weight[at] > 0.f) shell = sum[at] / weight[at];
    }
    return before + normal * (factor * shell);
}

kernel void PlanarFacePlanes(JOB_TABLE_ARGS(VertexPositionEditPushConstants)) {
    JOB_THREAD(pc, i);
    // Blender's bmo_planar_faces_exec keeps these original planes for every iteration.
    if (i >= pc.PlaneCount) return;
    const ElementWorkDomain faces{b, pc.Faces};
    const uint face = faces.Handle(i);
    const ConnectivityView topology{b, pc.Connectivity};
    const auto range = topology.FaceHalfedges(face);
    const auto position = [&](uint h) { return EditPosition(b, pc, topology.VertexOf(h)); };
    float3 center = 0.f;
    float total = 0.f;
    for (uint h = range.x; h < range.y; ++h) {
        const float3 p = position(h);
        const float weight = distance(p, position(h == range.x ? range.y - 1u : h - 1u)) +
            distance(p, position(h + 1u == range.y ? range.x : h + 1u));
        center += weight * p;
        total += weight;
    }
    if (total > 0.f) center /= total;
    const float3 normal = EditFaceNormal(b, pc, face);
    auto planes = reinterpret_cast<device packed_float4 *>(BindlessBufferMutable(uint, b, pc.Planes.Slot) + pc.Planes.Offset);
    planes[i] = packed_float4(float4(normal, -dot(normal, center)));
}

inline float3 PlanarPosition(uint v,float3 before,device const BindlessSet &b,constant VertexPositionEditPushConstants &pc) {
    const ConnectivityView topology{b, pc.Connectivity};
    const ElementWorkDomain faces{b, pc.Faces};
    const auto planes = reinterpret_cast<device const packed_float4 *>(BindlessBuffer(uint, b, pc.Planes.Slot) + pc.Planes.Offset);
    float3 target = 0.f;
    uint count = 0u;
    for (const auto item : topology.Fan(v)) {
        const uint index = faces.Index(item.y);
        if (index == InvalidOffset) continue;
        const float4 plane = float4(planes[index]);
        const float3 projected = before - plane.xyz * (dot(plane.xyz, before) + plane.w);
        target += (projected - target) / float(++count);
    }
    const float3 delta = target - before;
    const float3 position = count && dot(delta, delta) > 1e-10f ? before + pc.Factor * delta : before;
    return position;
}

inline float2 PositionStatistics(float2 value,uint lane,bool bounds,threadgroup float2 *partials) {
    const float2 total=bounds ? float2(simd_min(value.x),simd_max(value.y)) : float2(simd_sum(value.x),0.f);
    if ((lane&31u)==0u) partials[lane/32u]=total;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float2 result=bounds ? float2(INFINITY,-INFINITY) : float2(0.f);
    if (lane==0u) for (uint group=0u;group<8u;++group)
        result=bounds ? float2(min(result.x,partials[group].x),max(result.y,partials[group].y)) : result+partials[group];
    return result;
}

// Each tile of a job reduces its vertices' statistics into the job's partial of that tile.
kernel void PositionStatisticsGather(JOB_TABLE_ARGS(VertexPositionEditPushConstants)) {
    JOB_THREAD(pc, i);
    const bool bounds=pc.Operation==PositionEditOp::Warp;
    float2 value=bounds ? float2(INFINITY,-INFINITY) : float2(0.f);
    if (i<pc.Count) {
        const uint v=BindlessBuffer(uint,b,pc.Handles.Slot)[pc.Handles.Offset+i];
        const float3 position=EditPosition(b,pc,v);
        if (bounds) {
            device const auto &warp=*reinterpret_cast<device const WarpParameters *>(BindlessBuffer(uint,b,pc.Parameters.Slot)+pc.Parameters.Offset);
            value=float2(dot(position,float3(warp.Plane.X))+warp.Plane.Offset.x);
        } else value.x=distance(position,float3(pc.Center));
    }
    threadgroup float2 partials[8];
    const float2 total=PositionStatistics(value,lane,bounds,partials);
    if (lane==0u) reinterpret_cast<device packed_float2 *>(BindlessBufferMutable(float,b,pc.ReductionBlocks.Slot)+pc.ReductionBlocks.Offset)[tile]=packed_float2(total);
}

// Each tile of a job reduces its run of partials into the job's output partial of that tile.
kernel void PositionStatisticsReduce(JOB_TABLE_ARGS(PositionReducePushConstants)) {
    JOB_THREAD(pc, i);
    const auto input=reinterpret_cast<device const packed_float2 *>(BindlessBuffer(float,b,pc.Input.Slot)+pc.Input.Offset);
    const float2 value=i<pc.Count ? float2(input[i]) : pc.Bounds ? float2(INFINITY,-INFINITY) : float2(0.f);
    threadgroup float2 partials[8];
    const float2 total=PositionStatistics(value,lane,pc.Bounds!=0u,partials)*pc.Scale;
    if (lane==0u) reinterpret_cast<device packed_float2 *>(BindlessBufferMutable(float,b,pc.Output.Slot)+pc.Output.Offset)[tile]=packed_float2(total);
}

inline float3 ToSpherePosition(float3 before,device const BindlessSet &b,constant VertexPositionEditPushConstants &pc) {
    const float3 delta = before - float3(pc.Center);
    const float radius = length(delta), mean = BindlessBuffer(float, b, pc.ReductionResult.Slot)[pc.ReductionResult.Offset];
    return float3(pc.Center) + NormalizeOrZero(delta) * mix(radius, mean, pc.Factor);
}

inline float3 PushPullPosition(float3 before,device const BindlessSet &b,constant VertexPositionEditPushConstants &pc) {
    return before + pc.Factor * NormalizeOrZero(float3(pc.Center) - before);
}

// Transform displacement vectors and distance covectors on the host to account for nonuniform or reflected object scales.
inline float3 ShearPosition(float3 before,device const BindlessSet &b,constant VertexPositionEditPushConstants &pc) {
    const float distance = dot(before - float3(pc.Center), float3(pc.Gradient));
    return before + float3(pc.Direction) * (pc.Factor * distance);
}

inline float3 WarpPosition(float3 before,device const BindlessSet &b,constant VertexPositionEditPushConstants &pc) {
    device const WarpParameters &warp=*reinterpret_cast<device const WarpParameters *>(BindlessBuffer(uint,b,pc.Parameters.Slot)+pc.Parameters.Offset);
    float lo=warp.Minimum,hi=warp.Maximum;
    if (pc.Flags&PositionEditWarpAutoRange) {
        const auto bounds=BindlessBuffer(float,b,pc.ReductionResult.Slot)+pc.ReductionResult.Offset;
        lo=bounds[0]; hi=bounds[1];
    }
    float3 position=before;
    if (hi>lo) {
        const float x=dot(before,float3(warp.Plane.X))+warp.Plane.Offset.x,y=dot(before,float3(warp.Plane.Y))+warp.Plane.Offset.y;
        const float angle=-pc.Factor,phi=(clamp(x,lo,hi)-(lo+.5f*(hi-lo)))/(hi-lo)*angle;
        float2 warped{-sin(phi)*y,cos(phi)*y};
        if (x<lo) warped+=float2(-cos(.5f*angle),sin(.5f*angle))*(lo-x);
        else if (x>hi) warped+=float2(cos(.5f*angle),sin(.5f*angle))*(x-hi);
        position+=float3(warp.Plane.InverseX)*(warped.x-x)+float3(warp.Plane.InverseY)*(warped.y-y);
    }
    return position;
}

inline float3 BendPosition(float3 before,device const BindlessSet &b,constant VertexPositionEditPushConstants &pc) {
    // The half-angle identity avoids subtracting nearly equal cosines around a distant pivot.
    device const BendParameters &bend=*reinterpret_cast<device const BendParameters *>(BindlessBuffer(uint,b,pc.Parameters.Slot)+pc.Parameters.Offset);
    const float x=dot(before,float3(bend.Plane.X))+bend.Plane.Offset.x;
    const float y=dot(before,float3(bend.Plane.Y))+bend.Plane.Offset.y;
    float factor=x/bend.Radius;
    if (pc.Flags&PositionEditBendClamp) factor=clamp(factor,0.f,1.f);
    const float delta=bend.Radius*factor,angle=-pc.Factor*factor;
    const float sine=sin(angle),half_sine=sin(.5f*angle),cosine_minus_one=-2.f*half_sine*half_sine;
    const float dx=-delta+cosine_minus_one*(x-delta)-sine*(y-bend.Pivot);
    const float dy=sine*(x-delta)+cosine_minus_one*(y-bend.Pivot);
    const float3 position=before+float3(bend.Plane.InverseX)*dx+float3(bend.Plane.InverseY)*dy;
    return position;
}

// The 24-bit conversion stays in [0,1), including after float rounding.
inline float PositionRandom(uint handle,uint seed,uint stream) {
    return float(HashMix(handle^HashMix(seed+stream))>>8u)*(1.f/16777216.f);
}

inline float3 RandomizePosition(uint v,float3 before,float factor,device const BindlessSet &b,constant VertexPositionEditPushConstants &pc) {
    device const RandomizeParameters &settings=*reinterpret_cast<device const RandomizeParameters *>(BindlessBuffer(uint,b,pc.Parameters.Slot)+pc.Parameters.Offset);
    const float magnitude=mix(PositionRandom(v,settings.Seed,0x9e3779b9u),1.f,settings.Uniform);
    const float z=2.f*PositionRandom(v,settings.Seed,0x243f6a88u)-1.f;
    const float angle=6.28318530718f*PositionRandom(v,settings.Seed,0xb7e15162u);
    const float radius=sqrt(max(0.f,1.f-z*z));
    float3 direction{radius*cos(angle),radius*sin(angle),z};
    if (settings.Normal>0.f) {
        float3 normal=EditVertexNormal(b,pc,v);
        if (all(normal==float3(0.f))) normal=NormalizeOrZero(before);
        const float cosine=dot(direction,normal);
        if (cosine<0.f) normal=-normal;
        const float alignment=clamp(abs(cosine),0.f,1.f);
        float a=1.f-settings.Normal,c=settings.Normal;
        if (alignment<.9999f) {
            const float omega=acos(alignment),denominator=sin(omega);
            a=sin(a*omega)/denominator; c=sin(c*omega)/denominator;
        }
        direction=a*direction+c*normal;
    }
    return before+direction*(factor*magnitude);
}

inline float3 VertexSlideDelta(uint v,device const BindlessSet &b,constant VertexPositionEditPushConstants &pc) {
    device const VertexSlideParameters &settings=*reinterpret_cast<device const VertexSlideParameters *>(BindlessBuffer(uint,b,pc.Parameters.Slot)+pc.Parameters.Offset);
    const float3 before=EditPosition(b,pc,v);
    const ConnectivityView topology{b,pc.Connectivity};
    float best=-INFINITY;
    uint best_edge=InvalidOffset;
    float3 result=0.f;
    topology.ForEachIncidentEdge(v,[&](uint edge) {
        const float3 delta=EditPosition(b,pc,topology.OtherEnd(topology.EdgeHalfedge(edge),v))-before;
        const float score=dot(float3(settings.Direction),NormalizeOrZero(delta*float3(settings.Scale)));
        if (score>best || (score==best && edge<best_edge)) {
            best=score; best_edge=edge; result=delta;
        }
    });
    return result;
}

kernel void VertexSlideReference(
    device const BindlessSet &b [[buffer(BufferIndex_Bindless)]],
    constant VertexPositionEditPushConstants &pc [[buffer(BufferIndex_PushConstants)]]
) {
    device const VertexSlideParameters &settings=*reinterpret_cast<device const VertexSlideParameters *>(BindlessBuffer(uint,b,pc.Parameters.Slot)+pc.Parameters.Offset);
    BindlessBufferMutable(float,b,pc.ReductionResult.Slot)[pc.ReductionResult.Offset]=length(VertexSlideDelta(settings.Reference,b,pc));
}

inline float3 VertexSlidePosition(uint v,float3 before,device const BindlessSet &b,constant VertexPositionEditPushConstants &pc) {
    const float3 delta=VertexSlideDelta(v,b,pc);
    float3 position=before+delta*pc.Factor;
    if (pc.Flags&PositionEditSlideEven) {
        const float edge_length=length(delta);
        const float distance=pc.Factor*BindlessBuffer(float,b,pc.ReductionResult.Slot)[pc.ReductionResult.Offset];
        position=before;
        if (edge_length>1.1920928955078125e-7f)
            position+=(pc.Flags&PositionEditSlideFlipped ? delta : float3(0.f))+
                delta*((pc.Flags&PositionEditSlideFlipped ? -distance : distance)/edge_length);
    }
    return position;
}

inline float3 EdgeSlidePosition(uint i,float3 before,device const BindlessSet &b,constant VertexPositionEditPushConstants &pc) {
    device const auto &rails=reinterpret_cast<device const EdgeSlideDirections *>(BindlessBuffer(uint,b,pc.Parameters.Slot)+pc.Parameters.Offset)[i];
    const float3 positive=float3(rails.Positive),negative=float3(rails.Negative);
    float3 delta=0.f;
    if (pc.Flags&PositionEditSlideEven) {
        const float length_between=length(positive-negative);
        if (length_between>1.1920928955078125e-7f) {
            const bool flipped=pc.Flags&PositionEditSlideFlipped;
            const float reference=BindlessBuffer(float,b,pc.ReductionResult.Slot)[pc.ReductionResult.Offset];
            const float distance=reference*((flipped ? pc.Factor : -pc.Factor)+1.f)*.5f;
            const float t=min(length_between,distance)/length_between;
            const float3 a=flipped ? negative : positive,z=flipped ? positive : negative,line=z-a;
            const float middle=-dot(a,line)/dot(line,line);
            if (t<middle) delta=abs(middle)<1.1920928955078125e-7f ? float3(0.f) : a*(1.f-t/middle);
            else delta=abs(1.f-middle)<1.1920928955078125e-7f ? z : z*((t-middle)/(1.f-middle));
        }
    } else if (pc.Flags&PositionEditSlideUnclamped) {
        delta=all(positive==float3(0.f)) ? -negative*pc.Factor : positive*pc.Factor;
    } else delta=pc.Factor<0.f ? negative*(-pc.Factor) : positive*pc.Factor;
    return before+delta;
}

inline float3 TransformPosition(uint v, float3 before, device const BindlessSet &b, constant VertexPositionEditPushConstants &pc) {
    const auto parameters = reinterpret_cast<device const TransformPositionParameters *>(BindlessBuffer(uint, b, pc.Parameters.Slot) + pc.Parameters.Offset);
    const auto moved = [&](float3 p) {
        return mix(p, apply_geometry_edit_transform(p, parameters->Frame, float3(parameters->Pivot), float3(parameters->Mirror), parameters->Delta), pc.Factor);
    };
    if (parameters->Mask.Slot != InvalidSlot) {
        auto bits = BindlessBuffer(uint, b, parameters->Mask.Slot) + parameters->Mask.Offset;
        if (!MaskBit(bits, v)) {
            auto words = BindlessBuffer(uint, b, parameters->PointData.Slot) + parameters->PointData.Offset;
            device const auto &g = *reinterpret_cast<device const PointGeometry *>(words);
            if (g.Basis != PointBasis::Bezier) return before;
            const Strand s = StrandAt(words, g, words[g.Owners + v]);
            const uint side = (v - s.First) % 3;
            if (!side) return before;
            const uint end = s.First + s.Count;
            const uint anchor = side == 1 ? v - 1 : (v + 1 == end ? s.First : v + 1);
            if (!MaskBit(bits, anchor)) {
                if (!parameters->Align) return before;
                if (g.Wrap != CurveWrap::Periodic && (anchor == s.First || anchor + 1 == end)) return before;
                const uint partner = side == 1 ? (anchor == s.First ? end - 1 : anchor - 1) : anchor + 1;
                if (!MaskBit(bits, partner)) return before;
                const auto center = EditPosition(b, pc, anchor);
                const auto d = center - moved(EditPosition(b, pc, partner));
                return dot(d, d) > 0.f ? center + normalize(d) * length(before - center) : before;
            }
        }
    }
    float3 position = moved(before);
    for (uint axis = 0u; axis < 3u; ++axis)
        if (!(pc.Axes & (1u << axis))) position[axis] = before[axis];
    return position;
}

inline float3 AttributePosition(float3 before, float3 value, constant VertexPositionEditPushConstants &pc) {
    float3 position = mix(before, pc.Flags & PositionEditAttributeOffset ? before + value : value, pc.Factor);
    for (uint axis = 0u; axis < 3u; ++axis)
        if (!(pc.Axes & (1u << axis))) position[axis] = before[axis];
    return position;
}

inline float3 PlacePosition(uint v, float3 before, float3 first, device const BindlessSet &b, constant VertexPositionEditPushConstants &pc) {
    const float3 second = as_type<float3>(ReadNamedAttribute(b, pc.SecondInput, AttributeType::Vec3, v).xyz);
    return PlaceVertex(before, first, pc.Factor, second, pc.SecondFactor);
}

// Gather moved positions for the listed vertices using input(v) at each vertex.
template<typename Input> inline void GatherPosition(uint i, device const BindlessSet &b, constant VertexPositionEditPushConstants &pc, Input input) {
    if (i>=pc.Count) return;
    const auto transform = pc.Operation == PositionEditOp::Transform ? reinterpret_cast<device const TransformPositionParameters *>(BindlessBuffer(uint, b, pc.Parameters.Slot) + pc.Parameters.Offset) : nullptr;
    uint v;
    if (transform && transform->Blocks.Slot != InvalidSlot) {
        const auto block = BindlessBuffer(uint, b, transform->Blocks.Slot)[transform->Blocks.Offset + i / MeshElementBlockSize];
        v = block * MeshElementBlockSize + i % MeshElementBlockSize;
        BindlessBufferMutable(uint, b, pc.Handles.Slot)[pc.Handles.Offset + i] = v;
    } else v = BindlessBuffer(uint, b, pc.Handles.Slot)[pc.Handles.Offset + i];
    const float3 before=EditPosition(b,pc,v);
    const bool reads_input=pc.Operation==PositionEditOp::Attribute || pc.Operation==PositionEditOp::Place || pc.Operation==PositionEditOp::Smooth || pc.Operation==PositionEditOp::ShrinkFatten || pc.Operation==PositionEditOp::Randomize;
    const float4 value=reads_input ? input(v) : float4(0.f);
    float3 position=before;
    switch (pc.Operation) {
        case PositionEditOp::Transform: position = TransformPosition(v, before, b, pc); break;
        case PositionEditOp::Attribute: position=AttributePosition(before,value.xyz,pc); break;
        case PositionEditOp::Place: position=PlacePosition(v,before,value.xyz,b,pc); break;
        case PositionEditOp::SnapSymmetry: position=SnapSymmetryPosition(i,v,before,b,pc); break;
        case PositionEditOp::Smooth: position=SmoothPosition(v,before,value.x,b,pc); break;
        case PositionEditOp::ShrinkFatten: position=ShrinkFattenPosition(v,before,value.x,b,pc); break;
        case PositionEditOp::Planar: position=PlanarPosition(v,before,b,pc); break;
        case PositionEditOp::ToSphere: position=ToSpherePosition(before,b,pc); break;
        case PositionEditOp::PushPull: position=PushPullPosition(before,b,pc); break;
        case PositionEditOp::Shear: position=ShearPosition(before,b,pc); break;
        case PositionEditOp::Warp: position=WarpPosition(before,b,pc); break;
        case PositionEditOp::Bend: position=BendPosition(before,b,pc); break;
        case PositionEditOp::Randomize: position=RandomizePosition(v,before,value.x,b,pc); break;
        case PositionEditOp::VertexSlide: position=VertexSlidePosition(v,before,b,pc); break;
        case PositionEditOp::EdgeSlide: position=EdgeSlidePosition(i,before,b,pc); break;
        default: break;
    }
    auto output=reinterpret_cast<device packed_float3 *>(BindlessBufferMutable(uint,b,pc.Positions.Slot)+pc.Positions.Offset);
    output[i]=packed_float3(position);
}

kernel void PositionVerticesGather(JOB_TABLE_ARGS(VertexPositionEditPushConstants)) {
    JOB_THREAD(job, i);
    GatherPosition(i, b, job, [&](uint v) { return EditInput(b, job, v); });
}

// Use the program's first output at each vertex as the gather input.
kernel void OpPositionsDriver(JOB_TABLE_ARGS(OpPositionsJob), OpPrograms programs [[buffer(BufferIndex_Programs)]]) {
    JOB_THREAD(job, i);
    GatherPosition(i, b, job.Edit, [&](uint v) {
        const uint address = EditVertexAddress(b, job.Edit, v);
        const OpPoint p = OpPointAt(b, job.Call, {true, address, v, job.Call.Program.Needs & OpNeedsIndex ? AddressOrdinal(b, job.Call.Blocks, address) : 0u});
        uint out[OpMaxOutputWords];
        OpRun(programs, b, job.Call.Program, p, out);
        return job.Edit.Operation == PositionEditOp::Attribute ? float4(as_type<float>(out[0]), as_type<float>(out[1]), as_type<float>(out[2]), 0.f) : float4(as_type<float>(out[0]));
    });
}

// Writes the record's live vertex handles ascending into Handles, one thread per slot of its vertex blocks.
kernel void ListEditedVertices(JOB_TABLE_ARGS(EditedVerticesJob)) {
    JOB_TILE_THREAD(job, slot, MeshElementBlockSize);
    const uint v = BlockHandle(slot, b, job.Blocks);
    if (v == InvalidOffset) return;
    BindlessBufferMutable(uint, b, job.Handles.Slot)[job.Handles.Offset + ElementOrdinal(b, job.Blocks, tile, lane)] = v;
}

kernel void WriteEditedPositions(JOB_TABLE_ARGS(EditedVerticesJob)) {
    JOB_TILE_THREAD(job, i, EditedVerticesTile);
    if (i >= job.Count) return;
    const uint v = BindlessBuffer(uint, b, job.Handles.Slot)[job.Handles.Offset + i];
    const auto positions = reinterpret_cast<device const packed_float3 *>(BindlessBuffer(uint, b, job.Positions.Slot) + job.Positions.Offset);
    device auto &base = BindlessBufferMutable(Vertex, b, job.VertexSlot)[HandleAddress<MeshElementBlockSize>(b, job.VertexTable, v)];
    if (job.Shape.Count) {
        const uint index = LayerEntryIndex(job.Shape.Morph, v, job.Shape.Layer, job.Shape.Count);
        BindlessBufferMutable(MorphTargetVertex, b, job.Shape.Morph.Slot)[index].PositionDelta = float3(positions[i]) - float3(base.Position);
    } else base.Position = positions[i];
}
