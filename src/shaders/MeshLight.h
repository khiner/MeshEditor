#pragma once
#include "DirectEmitter.h"
#include "MeshLightGeometry.h"
#include "RayTracing.h"

inline RayTriangle MeshLightHit(const thread Scene &scene, DrawData draw, uint triangle) {
    const auto instance = scene.InstanceRecords(scene.View.InstanceRecordSlot)[draw.FirstInstance];
    return {draw, triangle, instance.ObjectId, instance.Mesh};
}

inline float3 MeshRadiance(const thread Scene &scene, uint i, float3 outgoing) {
    const auto light = MeshLightAt(scene, i);
    device const auto &s = light.Source;
    const auto world = scene.Model(light.Instance.Transform);
    const float area = s.Normalize ? BindlessBuffer(MeshLightTree, scene.B, scene.View.MeshLightSlot)[i + 1].Area : 1.f;
    if (!(area > 0)) return 0.f;
    return float3(s.Color) * (s.Intensity / area) * AngularEmission(scene, s, world.Linear.Unpack(), getLightEmissionDirection(world), outgoing);
}

// Choose the proposal once for the whole path. A poor distance or texture estimate can
// never remove a live endpoint. Multiply both path probabilities before mixing them.
constant float MeshSafety = 1.f / 64.f;
struct MeshChoice {
    float2 Pdf;
    bool Uniform;

    uint DrawUniform(uint count, float u) thread {
        Pdf /= float(count);
        return min(uint(u * float(count)), count - 1);
    }
    uint Draw(float4 weights, float4 counts, thread float &u) thread {
        const float total = SumWeights(counts);
        if (!(total > 0)) return InvalidOffset;
        const float4 uniform = counts / total;
        const float scale = max(max(weights.x, weights.y), max(weights.z, weights.w));
        const float4 scaled = scale > 0 && isfinite(scale) ? weights / scale : counts;
        const float4 guided = scaled / SumWeights(scaled);
        const float4 w = Uniform ? uniform : guided;
        const float pair = w.x + w.y;
        const bool right = pair <= 0 || (w.z + w.w > 0 && u >= pair);
        const uint first = right ? 2u : 0u;
        const float r = u - (right ? pair : 0.f);
        const uint k = first + uint(w[first] <= 0 || (w[first + 1] > 0 && r >= w[first]));
        Pdf *= float2(guided[k], uniform[k]);
        u = saturate((r - (k == first ? 0.f : w[first])) / w[k]);
        return k;
    }
};

inline device const MeshLightNode &MeshNode(device const float4 *raw, uint offset) {
    return *reinterpret_cast<device const MeshLightNode *>(raw + offset);
}

inline float MeshScore(device const MeshLightNode &node, float3 delta, float scale2) {
    return node.Weight / max(1.e-30f, dot(delta, delta) + .25f * scale2 * node.Radius * node.Radius);
}

// The levels are contiguous, from leaves to root. Stride counts original descendants,
// including a short final subtree whose last leaf may have several unary parents.
template<bool Placements>
inline uint DescendMeshLights(const thread Scene &scene, device const float4 *raw, uint level, uint total, uint receiver,
                              float3 position, float3x3 linear, float u, thread MeshChoice &choice) {
    constexpr uint width = Placements ? 1 : 4;
    const float scale2 = Placements ? 1.f : LightScaleSquared(linear);
    uint base = 0, count = total;
    if (total > width) {
        const uint stride = 1u << ((31u - clz(total - 1u)) & ~1u);
        uint at = level;
        for (uint step = stride; step >= width; step >>= 2) {
            // A distant, uniformly weighted region needs only one count-weighted draw.
            device const auto &parent = MeshNode(raw, at);
            if ((!Placements || !EnableLightLinks) && parent.UniformCount == count) {
                const float3 center = Placements ? float3(parent.Center) : linear * float3(parent.Center);
                const float3 delta = center - position;
                if (dot(delta, delta) > (Placements ? 4.f : 1.f) * scale2 * parent.Radius * parent.Radius)
                    return base + choice.DrawUniform(count, u);
            }
            level -= 2 * ((total - 1) / step + 1);
            const uint first = level + 2 * (base / step);
            float4 weights(0), counts(0);
            for (uint k = 0; k < 4 && k * step < count; ++k) {
                device const auto &child = MeshNode(raw, first + 2 * k);
                if (Placements && EnableLightLinks && !scene.Includes(child.Receivers, receiver)) continue;
                if (!Placements && !(child.Area > 0)) continue;
                const float3 center = Placements ? float3(child.Center) : linear * float3(child.Center);
                weights[k] = MeshScore(child, center - position, scale2);
                counts[k] = float(min(step, count - k * step));
            }
            const uint k = choice.Draw(weights, counts, u);
            if (k == InvalidOffset) return InvalidOffset;
            at = first + 2 * k;
            base += k * step;
            count = min(step, count - k * step);
        }
    }
    if (Placements) return base;
    if (total <= width && MeshNode(raw, level).UniformCount == count) return choice.DrawUniform(count, u);
    const float4 weights = raw[level - ((total - 1) / 4 + 1) + base / 4];
    const float4 counts = select(float4(0), float4(1), weights >= 0);
    const uint k = choice.Draw(max(weights, 0.f), counts, u);
    return k == InvalidOffset ? InvalidOffset : base + k;
}

inline uint SelectMeshLight(const thread Scene &scene, device const float4 *raw, uint receiver, float3 position, float u, thread MeshChoice &choice) {
    const uint count = scene.View.MeshLightCount;
    if (count == 1) return 0;
    const auto world = *reinterpret_cast<device const MeshLightWorld *>(raw);
    device const auto *order = reinterpret_cast<device const uint *>(raw + world.Order);
    if (EnableLightLinks && world.Links) {
        device const auto *links = reinterpret_cast<device const uint2 *>(raw + world.Links);
        const uint lo = PartitionPoint(world.LinkCount, [&](uint i) { return links[i].x < receiver; });
        if (lo == world.LinkCount || links[lo].x != receiver) return InvalidOffset;
        if (lo + 1 == world.LinkCount || links[lo + 1].x != receiver) return order[links[lo].y];
        if (lo + 4 >= world.LinkCount || links[lo + 4].x != receiver) {
            const uint first = world.Order + (count + 3) / 4;
            float4 weights(0), counts(0);
            for (uint k = 0; k < 4 && lo + k < world.LinkCount && links[lo + k].x == receiver; ++k) {
                device const auto &child = MeshNode(raw, first + 2 * links[lo + k].y);
                weights[k] = MeshScore(child, float3(child.Center) - position, 1.f);
                counts[k] = 1;
            }
            return order[links[lo + choice.Draw(weights, counts, u)].y];
        }
    }
    const uint i = DescendMeshLights<true>(scene, raw, world.Root, count, receiver, position, float3x3(1.f), u, choice);
    return i == InvalidOffset ? InvalidOffset : order[i];
}

inline float3 MeshTint(const thread Scene &scene, OpPrograms programs, const thread RayTriangle &hit, float2 bary, float3 outgoing, uint index, device const PBRMaterial &m) {
    if (GraphCoverage && scene.View.PatternSlot != InvalidSlot) {
        const auto pattern = BindlessBuffer(MaterialPattern, scene.B, scene.View.PatternSlot)[index];
        if (pattern.Glow.Index != InvalidOffset) {
            uint values[3];
            RayBoundaryProgram(programs, scene, hit, bary, pattern, pattern.Glow, outgoing, values);
            return as_type<float3>(uint3(values[0], values[1], values[2]));
        }
    }
    const TextureInfo tex = m.EmissiveTexture;
    if (!ReadsTextures || tex.Slot == InvalidSlot) return m.EmissiveFactor;
    const auto uvs = scene.MeshAttribute(hit.Draw, FirstUvColumn + tex.TexCoord);
    return float3(m.EmissiveFactor) * RaySurfaceTexel(scene, tex, hit.UvOpacity(scene, bary, uvs).xy).rgb;
}

__attribute__((noinline)) EmitterLight SampleMeshLight(const thread Scene &scene, OpPrograms programs, uint receiver, float3 position, float4 u, thread uint &index) {
    device const auto *nodes = BindlessBuffer(float4, scene.B, scene.View.MeshLightSlot);
    MeshChoice choice{float2(1), u.x < MeshSafety};
    const float select = choice.Uniform ? u.x / MeshSafety : (u.x - MeshSafety) / (1.f - MeshSafety);
    index = SelectMeshLight(scene, nodes, receiver, position, select, choice);
    if (index == InvalidOffset) return {};
    const auto light = MeshLightAt(scene, index);
    if (EnableLightLinks && !scene.Includes(light.Instance.Receivers, receiver)) return {};
    const auto tree = reinterpret_cast<device const MeshLightTree *>(nodes)[index + 1];
    if (!tree.Count) return {};
    const uint slot = light.Instance.Transform;
    const auto world = scene.Model(slot);
    const auto m = world.Linear.Unpack();
    const uint code = DescendMeshLights<false>(scene, nodes, tree.Root, tree.Count, receiver, position - float3(world.P), m, u.y, choice);
    const float pdf = mix(choice.Pdf.x, choice.Pdf.y, MeshSafety);
    if (code == InvalidOffset || !(pdf > 0)) return {};
    const uint t = code >> (2 * tree.Subdivision);
    const auto draw = scene.InstanceDraw(slot);
    const auto local = LightTriangleOf(scene, draw, t);
    const float3 e = m * local.E, f = m * local.F;
    const float area = TriangleArea(e, f) / float(1u << (2 * tree.Subdivision));
    if (!(area > 0)) return {};
    const float2 b = MeshLightBary(code, tree.Subdivision, u.z + u.w > 1.f ? 1.f - u.zw : u.zw).xy;
    const float3 p = TransformPoint(world, local.P) + e * b.x + f * b.y;
    const float3 delta = p - position;
    const float d2 = dot(delta, delta);
    if (!(d2 > 0)) return {};
    const float3 L = delta * rsqrt(d2), n = RayGeometricNormal(scene, draw, e, f);
    const auto hit = MeshLightHit(scene, draw, t);
    const uint material = hit.Material(scene);
    device const auto &surface = scene.Materials(scene.View.MaterialSlot)[material];
    const float facing = dot(n, -L);
    if (facing <= 0 && !surface.DoubleSided) return {};
    const auto mode = MeshLightMode(light.Source, material, surface);
    float3 color = MeshRadiance(scene, index, -L);
    if (mode == MaterialSync::TintByMaterialGlow) color *= MeshTint(scene, programs, hit, b, -L, material, surface);
    if (mode != MaterialSync::LightOnly && surface.AlphaMode != MaterialAlphaMode::Opaque && !TransparentSurface(surface)) {
        const float alpha = RayCoverage(programs, scene, hit, b, material, surface);
        color *= surface.AlphaMode == MaterialAlphaMode::Mask ? step(surface.AlphaCutoff, alpha) : saturate(alpha);
    }
    const float scale = area * abs(facing) * LightFalloff(light.Source.Range, sqrt(d2)) / (d2 * pdf);
    return {color * scale, L, RayOrigin(p, n, -L) - position};
}
