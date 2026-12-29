#pragma once
#include "VisibilityMotion.metal"
#include "gpu/MaterialPattern.h"
#include "gpu/RenderVarPushConstants.h"
#include "tonemapping.metal"

// Fetch from the same row as the material program, including per-placement overrides.
inline uint4 OutputAttribute(const thread Scene &scene, constant RenderVarPushConstants &pc, RenderVarField field, const thread ResolvedVisibility &resolved, const thread DecodedSurface &hit) {
    const auto draw = resolved.Draw;
    if (field.Column >= scene.View.AttributeColumns || draw.AttributeRow == InvalidOffset) return 0u;
    uint row = draw.AttributeRow, point = 0;
    if (pc.Bindings != InvalidSlot) {
        const auto binding = reinterpret_cast<device const PatternBinding *>(BindlessBuffer(uint, scene.B, pc.Bindings) + pc.BindingStart)[draw.FirstInstance];
        if (binding.Row != InvalidOffset) row = binding.Row;
        point = binding.Point;
    }
    const auto a = BindlessBuffer(OpAttributeRef, scene.B, scene.View.AttributeRowSlot)[row * scene.View.AttributeColumns + field.Column];
    if (draw.PointData.Slot != InvalidSlot && (field.Column == ColorColumn || field.Column == OpacityColumn)) {
        // Packed display fields already include the curve basis and any authored indexing.
        device const auto &shape = PointShape(scene, draw);
        if (field.Column == ColorColumn && shape.Color.Offset) return as_type<uint4>(float4(hit.V.VertexColor.rgb, 0));
        if (field.Column == OpacityColumn && shape.Opacity.Offset) return as_type<uint4>(float4(hit.V.VertexColor.a, 0, 0, 0));
    }
    if (a.Values.ValuesSlot == InvalidSlot) return 0u;
    const auto read = [&](uint i) { return ReadNamedAttribute(scene.B, a.Values, field.Type, i); };
    if (a.Element == OpElement::Placement) return read(point);
    if (a.Element == OpElement::Constant) return read(0u);
    const bool discrete = field.Type == AttributeType::Int || field.Type == AttributeType::Bool;
    // Analytic points and curves use triangle shading but have no mesh corners.
    const auto topology = MeshletPrimitiveTopology(resolved.Meshlet);
    if (topology != uint(MeshPrimitiveTopology::Triangle)) {
        if (a.Element != OpElement::Vertices) return 0u;
        const float t = hit.PointCoord.x;
        if (draw.PointData.Slot != InvalidSlot) {
            const auto span = ReadPoint(scene, draw, resolved.Triangle);
            if (CloudBasis(span.Basis)) return read(resolved.Triangle);
            const auto s = span.Stencil;
            if (discrete) {
                const auto basis = ControlHull(span.Basis, s, float4(1, 0, 0, 0), float4(0, 1, 0, 0), float4(0, 0, 1, 0), float4(0, 0, 0, 1));
                const float4 w = EvaluateHull(basis, t);
                const float best = max(max(w.x, w.y), max(w.z, w.w));
                return read(w.x == best ? s.A : w.y == best ? s.B :
                                w.z == best                 ? s.C :
                                                              s.D);
            }
            const auto hull = FieldHull(PointDomain::Vertex, span.Basis, s, span.Owner, [&](uint i) { return as_type<float4>(read(i)); });
            return as_type<uint4>(EvaluateHull(hull, t));
        }
        const auto end = [&](uint q) { return read(NonTriangleVertexId(resolved.Payloads, resolved.Meshlet, topology, resolved.LocalTriangle / 2u, q)); };
        if (topology == uint(MeshPrimitiveTopology::Point)) return end(0u);
        if (discrete) return end(t > .5f ? 2u : 0u);
        return as_type<uint4>(mix(as_type<float4>(end(0u)), as_type<float4>(end(2u)), t));
    }
    const uint3 corners = hit.Uvs.Corners;
    if (a.Element == OpElement::Face) return read(scene.CornerFace(draw, corners[0]));
    const auto corner = [&](uint i) { return read(a.Element == OpElement::Corners ? corners[i] : scene.CornerVertex(draw, corners[i])); };
    const float3 w = hit.Uvs.Weights.Value;
    if (discrete) return corner(w.x >= max(w.y, w.z) ? 0u : w.y >= w.z ? 1u :
                                                                         2u);
    return as_type<uint4>(w.x * as_type<float4>(corner(0u)) + w.y * as_type<float4>(corner(1u)) + w.z * as_type<float4>(corner(2u)));
}

#ifdef MATERIAL_OUTPUT
kernel void ExtractMaterialVars(RASTER_RAY_ARGS,
#else
kernel void ExtractRenderVars(
#endif
                                uint2 local [[thread_position_in_grid]], SCENE_ARGS, constant RenderVarPushConstants &pc [[buffer(BufferIndex_PushConstants)]], device const RenderVarField *fields [[buffer(7)]], constant SceneViewUBO &future [[buffer(9)]], texture2d<uint, access::read> visibility [[texture(0)]], texture2d<float, access::read_write> radiance [[texture(1)]], depth2d<float, access::read> depth [[texture(2)]]) {
    const uint2 xy = local + uint2(0, pc.FirstRow);
    const uint width = radiance.get_width();
    const uint pixel = local.y * width + local.x;
    device uint *base = BindlessBufferMutable(uint, bindless, pc.Slot);
    device uint *dest = base + pixel * pc.Words;
    const float4 rgba = (pc.ColorWord != InvalidOffset || pc.Lighting) ? radiance.read(xy) : float4(0);
    if (pc.ColorWord != InvalidOffset) {
        if (pc.Words != 0u) {
            dest[pc.ColorWord] = as_type<uint>(half2(rgba.xy));
            dest[pc.ColorWord + 1] = as_type<uint>(half2(rgba.zw));
        }
        if (pc.Preview && fields[0].Source == OutputChannel::Alpha) radiance.write(float4(rgba.aaa, 1.f), xy);
        if (pc.Display != InvalidOffset) {
            const float3 rgb = SceneToDisplay(max(rgba.rgb / (rgba.a > 0.f ? rgba.a : 1.f), 0.f), true);
            base[pc.Display + pixel] = pack_float_to_unorm4x8(float4(rgb, rgba.a));
        }
    }
    if (!pc.Surface) return;
    const Scene scene{bindless, view, theme, workspace};
    const uint id = visibility.read(xy).x;
    const auto resolved = ResolveVisibilityId(id, bindless, view, theme, workspace, pc.Decode.Visibility);
    const auto hit = DecodeVisibilityResolved(scene, resolved, float2(xy) + .5f, pc.Attributes != 0);
    const auto rotation = view.ViewRotation.Unpack();
    const float3 eye = hit.Valid ? rotation * (hit.V.WorldPosition - float3(view.CameraPosition)) : float3(0);
    float3 n = hit.Valid ? ShadingWorldNormal(hit.V) : float3(0);
    n = dot(n, n) > 1.e-20f && all(isfinite(n)) ? normalize(n) : float3(0);
#ifdef MATERIAL_OUTPUT
    float3 diffuse(0), glossy(0), emission(0);
    if (hit.Valid) {
        const RayScene rays = RASTER_RAYS;
        PbrContext ctx{scene, hit.V};
        ctx.LightLut = light_lut;
        ctx.SetSurface(hit, PixelPatternWord(view, hit.Topology, xy));
        float4 base, unlit;
        const bool flat = ShadeUnlit<false, false>(scene, view, ctx, hit.Topology, hit.PointCoord, base, unlit);
        if (flat && hit.Topology != uint(MeshPrimitiveTopology::Triangle)) base = unlit;
        const auto cl = EvaluatePbrMaterial<false>(scene, view, ctx, base, light_lut);
        const auto ao = ctx.Occlusion(*cl.Material).Value;
        emission = cl.HasSurface() ? SurfaceTerms(cl).Emission() : cl.Emission;
        base = cl.BaseColor;
        if (cl.Material->AlphaMode == MaterialAlphaMode::Blend && !TransparentSurface(*cl.Material)) base.a = cl.Opacity;
        if (pc.Lighting && !flat && !(EnableMatte && (scene.InstanceStates(view.InstanceStateSlot)[hit.InstanceSlot] & InstanceMatte))) {
            DirectLights<false, false>(scene, view, ctx, rays, cl, [&](PbrLightColor l, float3 visibility, bool) {
                diffuse += l.Diffuse * visibility;
                glossy += l.Glossy * visibility;
            });
            diffuse *= view.Exposure * base.a;
            glossy *= view.Exposure * base.a;
        }
        for (uint i = 0; i < pc.Count; ++i) {
            const auto field = fields[i];
            if (field.Diagnostic == DebugChannel::None) continue;
            const float3 value = MaterialChannel(field.Diagnostic, ctx, cl, ao, base, emission, false);
            for (uint j = 0; j < AttributeComponents(field.Type); ++j) dest[field.Word + j] = as_type<uint>(value[j]);
            if (pc.Preview) radiance.write(float4(MaterialChannel(field.Diagnostic, ctx, cl, ao, base, emission, true), 1.f), xy);
        }
    }
#endif
    for (uint i = 0; i < pc.Count; ++i) {
        const auto field = fields[i];
        if (field.Source <= OutputChannel::Alpha || (hit.Valid && field.Diagnostic != DebugChannel::None)) continue;
        float4 v(0);
        // Motion and the residual light also describe pixels without a surface.
        if (field.Source == OutputChannel::Motion) {
            const Scene next{bindless, future, theme, workspace};
            const float2 size(width, radiance.get_height());
            v.xy = VisibilityMotion(scene, next, scene, pc.Decode, id, depth.read(xy), (float2(xy) + .5f) / size).xy * size;
        }
#ifdef MATERIAL_OUTPUT
        else if (field.Source == OutputChannel::Indirect)
            v.xyz = rgba.rgb - diffuse - glossy - emission;
        else if (field.Source == OutputChannel::DirectDiffuse) v.xyz = diffuse;
        else if (field.Source == OutputChannel::DirectGlossy) v.xyz = glossy;
#endif
        else if (field.Source == OutputChannel::Depth) v.x = hit.Valid ? -eye.z : INFINITY;
        else if (hit.Valid) {
            switch (field.Source) {
                case OutputChannel::Normal: v.xyz = n; break;
                case OutputChannel::EyeNormal: v.xyz = rotation * n; break;
                case OutputChannel::Geometric: v.xyz = hit.GeometricNormal; break;
                case OutputChannel::Position: v.xyz = hit.V.WorldPosition; break;
                case OutputChannel::EyePosition: v.xyz = eye; break;
                case OutputChannel::Id: v.x = as_type<float>(hit.ObjectId); break;
                case OutputChannel::ElementId: v.x = as_type<float>(hit.ElementId); break;
                case OutputChannel::MaterialId: v.x = as_type<float>(hit.V.MaterialIndex + 1u); break;
                case OutputChannel::Uv:
                case OutputChannel::Uv1:
                case OutputChannel::Primvar: v = as_type<float4>(OutputAttribute(scene, pc, field, resolved, hit)); break;
                default: break;
            }
        }
        const auto count = AttributeComponents(field.Type);
        for (uint j = 0; j < count; ++j) dest[field.Word + j] = as_type<uint>(v[j]);
        if (!pc.Preview) continue;
        float3 display = count == 1 ? v.xxx : v.xyz;
        if (field.Source == OutputChannel::Depth) display = float3(hit.Valid ? 1.f - saturate((v.x - pc.Near) / max(1e-6f, pc.Far - pc.Near)) : 0.f);
        if (field.Source == OutputChannel::Normal || field.Source == OutputChannel::EyeNormal || field.Source == OutputChannel::Geometric) display = hit.Valid ? display * .5f + .5f : float3(0);
        if (field.Type == AttributeType::Bool) display = float3(as_type<uint>(v.x));
        if (field.Type == AttributeType::Int) {
            const uint key = as_type<uint>(v.x) * 2654435761u;
            display = float3(key & 255u, (key >> 8u) & 255u, (key >> 16u) & 255u) / 255.f;
        }
        radiance.write(float4(display, 1.f), xy);
    }
}
