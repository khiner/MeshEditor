#pragma once
// Adapted from KhronosGroup/glTF-Sample-Renderer.
#include "PbrLobes.h"
#include "SceneUBO.metal"
#include "gpu/MaterialPattern.h"
#include "gpu/PbrFeature.h"

struct NormalInfo {
    float3 ng;
    float3 t;
    float3 b;
    float3 n;
    float3 ntex;
};

inline float clampedDot(float3 x, float3 y) { return clamp(dot(x, y), 0.0f, 1.0f); }

// Rotates the tangent frame by the KHR_texture_transform UV rotation to align sampled normal-map components.
inline float3x3 GetNormalMapTBN(float3 t, float3 b, float3 n, float uv_rotation) {
    const float c = cos(uv_rotation);
    const float s = sin(uv_rotation);
    return float3x3(c * t - s * b, s * t + c * b, n);
}

// Return the first pattern input word for a triangle pixel or zero for other surfaces.
// Skip pattern word reads for materials without a pattern.
inline uint PixelPatternWord(constant SceneViewUBO &view, uint topology, uint2 pixel) {
    return EnablePatterns && topology == uint(MeshPrimitiveTopology::Triangle) ? PatternPixelWord(view, pixel) : 0u;
}

// Value is the raw occlusion and Scale includes texture strength for lighting beneath the coat.
struct PbrOcclusion {
    float Value, Scale;
};

#ifdef FILTER_AREA_SHADOWS
#include "RayShadowNeighborhood.h"
#endif
inline bool UsesOpenPbr(device const PBRMaterial &m) { return EnableOpenPbr && (!MixedModels || m.Model == SurfaceModel::OpenPbr); }
inline bool UsesPreview(device const PBRMaterial &m) { return EnableUsdPreview && (!MixedModels || m.Model == SurfaceModel::UsdPreview); }

// Use the local scene copy for material lookups and the caller's scene for lighting.
struct PbrContext {
    Scene S;
    const thread MeshVaryings &In;
    float2 UvDx[4];
    float2 UvDy[4];
    bool ExplicitGradients;
    bool Secondary, Opaque;
    float3 Outgoing, PositionDx, PositionDy, GeometricNormal;
    float Footprint;
    uint SampleOffset;
    const thread RayMediumState *Media;
#ifdef FILTER_AREA_SHADOWS
    ShadowNeighborhood ShadowNeighbors;
#endif
    texture2d_array<float> LightLut;
    uint PatternWord;
    uint InstanceSlot = InvalidOffset;

    void SetSurface(const thread DecodedSurface &decoded, uint pattern_word) {
        ExplicitGradients = true;
        PatternWord = pattern_word;
        InstanceSlot = decoded.InstanceSlot;
        GeometricNormal = decoded.GeometricNormal;
        PositionDx = decoded.PositionDx;
        PositionDy = decoded.PositionDy;
        for (uint set = 0; set < ShadedUvSets; ++set) {
            UvDx[set] = decoded.UvDx[set];
            UvDy[set] = decoded.UvDy[set];
        }
    }

    float3 ViewDirection() const { return Secondary ? Outgoing : normalize(TowardViewer(S.View, In.WorldPosition)); }

    float2 GetUv(TextureInfo tex) const {
        return ApplyUvTransform(RayUv(In, tex.TexCoord), float2(tex.UvOffset), float2(tex.UvScale), tex.UvRotation);
    }
    uint UvSet(TextureInfo tex) const { return ShadedUvSets > 1u ? min(uint(tex.TexCoord), 3u) : 0u; }
    float4 SampleTexture(TextureInfo tex) const {
        // A variant without the Textures feature compiles no texture sampling.
        if (ShadedUvSets == 0u) return float4(1.0f);
        const float2 uv = GetUv(tex);
        if (!ExplicitGradients) return S.SampleImage(tex, uv);
        const uint set = UvSet(tex);
        const float2 scale = float2(tex.UvScale);
        const float footprint = Secondary ? Footprint : 1.0f;
        return S.SampleImageGrad(tex, uv, TransformUvGradient(UvDx[set] * footprint, scale, tex.UvRotation), TransformUvGradient(UvDy[set] * footprint, scale, tex.UvRotation));
    }

    uint64_t MaterialPatternInputs() const { return BindlessBuffer(MaterialPattern, S.B, S.View.PatternSlot)[In.MaterialIndex].Inputs; }
    uint OutputWord() const {
        return PackedPatterns && PatternWord ? BindlessBuffer(uint, S.B, S.View.PatternWordSlot)[PatternWord] : PatternWord;
    }
    bool Computes(PbrInput input) const {
        const bool enabled = ((PbrInputTriples >> uint(input)) & 1u) ? PatternVectors : PatternScalars;
        return EnablePatterns && enabled && OutputWord() != 0u && ((MaterialPatternInputs() >> uint(input)) & 1u) != 0u;
    }
    bool Compiled(uint64_t mask) const {
        const auto pattern = BindlessBuffer(MaterialPattern, S.B, S.View.PatternSlot)[In.MaterialIndex];
        return (pattern.Inputs & mask) && (!pattern.Words || OutputWord());
    }
    bool Distribution() const { return EnableMaterialXSurface && Compiled(DistributionInputs); }
    device const float *PatternValue(PbrInput input) const { return BindlessBuffer(float, S.B, S.View.PatternWordSlot) + OutputWord() + PbrInputWord(MaterialPatternInputs(), input); }
    float Computed(PbrInput input) const { return *PatternValue(input); }
    float3 Computed3(PbrInput input) const {
        device const float *value = PatternValue(input);
        return float3(value[0], value[1], value[2]);
    }

    // The value in the texture's channel, or in glTF's channel `packed` without the TextureChannels feature.
    float SampleChannel(TextureChannel tex, ColorChannel packed) const { return SampleTexture(tex.Texture)[uint(ReadsChannels ? tex.Channel : packed)]; }
    // Reuse texel when the texture matches sampled.
    float ChannelBeside(TextureChannel tex, TextureInfo sampled, bool holds, float4 texel) const {
        const TextureInfo t = tex.Texture;
        const bool same = holds && t.Slot == sampled.Slot && t.TexCoord == sampled.TexCoord && t.Sampling == sampled.Sampling && all(float2(t.UvOffset) == float2(sampled.UvOffset)) && all(float2(t.UvScale) == float2(sampled.UvScale)) && t.UvRotation == sampled.UvRotation;
        return (same ? texel : SampleTexture(t))[uint(tex.Channel)];
    }

    // Sample the texture only for inputs without computed values.
    bool Samples(TextureInfo tex, PbrInput input) const { return ShadedUvSets && tex.Slot != InvalidSlot && !Computes(input); }
    bool Samples(TextureChannel tex, PbrInput input) const { return Samples(tex.Texture, input); }

    // Without the TextureChannels feature, metallic and roughness read the blue and green channels of one sample of the roughness texture.
    float2 MetallicRoughness(device const PBRMaterial &m) const {
        float2 values(m.MetallicFactor, m.RoughnessFactor);
        if (ReadsChannels) {
            const bool roughness = Samples(m.RoughnessTexture, PbrInput::Roughness);
            const float4 texel = roughness ? SampleTexture(m.RoughnessTexture.Texture) : float4(1.0f);
            values.y *= texel[uint(m.RoughnessTexture.Channel)];
            if (Samples(m.MetallicTexture, PbrInput::Metallic)) values.x *= ChannelBeside(m.MetallicTexture, m.RoughnessTexture.Texture, roughness, texel);
        } else if (Samples(m.RoughnessTexture, PbrInput::Metallic) || Samples(m.RoughnessTexture, PbrInput::Roughness)) values *= SampleTexture(m.RoughnessTexture.Texture).bg;
        if (Computes(PbrInput::Metallic)) values.x = Computed(PbrInput::Metallic);
        if (Computes(PbrInput::Roughness)) values.y = Computed(PbrInput::Roughness);
        return values;
    }

    float Value(PbrInput input, float value) const { return Computes(input) ? Computed(input) : value; }
    float3 Value(PbrInput input, float3 value) const { return Computes(input) ? Computed3(input) : value; }
    float Value(PbrInput input, float factor, TextureChannel tex, ColorChannel packed) const {
        if (Computes(input)) return Computed(input);
        return ShadedUvSets && tex.Texture.Slot != InvalidSlot ? factor * SampleChannel(tex, packed) : factor;
    }
    float3 Value(PbrInput input, float3 factor, TextureInfo tex) const {
        if (Computes(input)) return Computed3(input);
        return ShadedUvSets && tex.Slot != InvalidSlot ? factor * SampleTexture(tex).rgb : factor;
    }

    float4 SpecularColorStrength(device const PBRMaterial &m) const {
        float4 specular(float3(m.Specular.ColorFactor), m.Specular.Factor);
        if (Samples(m.Specular.ColorTexture, PbrInput::SpecularColor)) specular.rgb *= SampleTexture(m.Specular.ColorTexture).rgb;
        if (Samples(m.Specular.Texture, PbrInput::Specular)) specular.a *= SampleChannel(m.Specular.Texture, ColorChannel::Alpha);
        if (Computes(PbrInput::SpecularColor)) specular.rgb = Computed3(PbrInput::SpecularColor);
        if (Computes(PbrInput::Specular)) specular.a = Computed(PbrInput::Specular);
        return specular;
    }

    // Pass film thickness to each graph in its declared unit.
    float2 ThinFilm(device const PBRMaterial &m) const {
        const float weight = Value(PbrInput::Iridescence, m.Iridescence.Factor, m.Iridescence.Texture, ColorChannel::Red);
        float thickness = m.Iridescence.ThicknessMaximum;
        if (Computes(PbrInput::IridescenceThickness)) {
            thickness = Computed(PbrInput::IridescenceThickness);
        } else if (m.Iridescence.ThicknessTexture.Texture.Slot != InvalidSlot) {
            thickness = mix(m.Iridescence.ThicknessMinimum, m.Iridescence.ThicknessMaximum, SampleChannel(m.Iridescence.ThicknessTexture, ColorChannel::Green));
        }
        return float2(thickness > 0 ? saturate(weight) : 0.f, thickness);
    }

    float Ior(device const PBRMaterial &m) const { return Value(PbrInput::Ior, m.Ior); }
    // The volume's thickness in world space.
    float Thickness(device const PBRMaterial &m) const {
        float thickness = m.Volume.ThicknessFactor * In.WorldScale;
        if (Samples(m.Volume.ThicknessTexture, PbrInput::Thickness)) thickness *= SampleChannel(m.Volume.ThicknessTexture, ColorChannel::Green);
        if (Computes(PbrInput::Thickness)) thickness = Computed(PbrInput::Thickness) * In.WorldScale;
        return thickness;
    }
    PbrOcclusion Occlusion(device const PBRMaterial &m) const {
        if (Computes(PbrInput::Occlusion)) {
            const float occlusion = Computed(PbrInput::Occlusion);
            return {occlusion, occlusion};
        }
        const bool textured = ShadedUvSets && m.OcclusionTexture.Texture.Slot != InvalidSlot;
        const float occlusion = textured ? SampleChannel(m.OcclusionTexture, ColorChannel::Red) : 1.0f;
        if (UsesPreview(m)) {
            const float value = m.OcclusionStrength * occlusion;
            return {value, value};
        }
        return {occlusion, 1.0f + m.OcclusionStrength * (occlusion - 1.0f)};
    }

    float3 NormalMap(PbrInput input, TextureInfo texture, float2 scale) const {
        const float3 n = Computes(input) ? Computed3(input) : (SampleTexture(texture).rgb * 2.f - 1.f) * float3(scale, 1.f);
        return dot(n, n) > 0.f ? normalize(n) : float3(0, 0, 1);
    }

    template<bool Raster> NormalInfo GetNormalInfo(device const PBRMaterial &material) const {
        float3 ng = normalize(ShadingWorldNormal(In));
        const bool back = Raster ? !IsFrontFacing(S, ng, In.WorldPosition) : dot(ng, ViewDirection()) < 0.0f;
        if (!TangentFrame) {
            if (back) ng = -ng;
            return {.ng = ng, .n = ng, .ntex = float3(0.0f, 0.0f, 1.0f)};
        }
        const float2 uv = RayUv(In, material.NormalTexture.TexCoord);
        float3 t;
        float3 b;
        if (length(In.WorldTangent.xyz) > 1e-8f) {
            t = normalize(In.WorldTangent.xyz - ng * dot(ng, In.WorldTangent.xyz));
            b = normalize(cross(ng, t) * In.WorldTangent.w);
        } else {
            float3 pos_dx = PositionDx, pos_dy = PositionDy;
            float2 uv_dx = UvDx[UvSet(material.NormalTexture)];
            float2 uv_dy = UvDy[UvSet(material.NormalTexture)];
            if constexpr (Raster) {
                pos_dx = dfdx(In.WorldPosition);
                pos_dy = dfdy(In.WorldPosition);
                uv_dx = dfdx(uv);
                uv_dy = dfdy(uv);
            }
            const float uv_scale = max(max(abs(uv_dx.x), abs(uv_dx.y)), max(abs(uv_dy.x), abs(uv_dy.y)));
            if (uv_scale > 0.0f) {
                uv_dx /= uv_scale;
                uv_dy /= uv_scale;
            }
            const float det = uv_dx.x * uv_dy.y - uv_dy.x * uv_dx.y;
            const float3 derivative_t = sign(det) * (uv_dy.y * pos_dx - uv_dx.y * pos_dy);
            const float3 derivative_b = sign(det) * (uv_dx.x * pos_dy - uv_dy.x * pos_dx);
            const float3 projected_t = derivative_t - ng * dot(ng, derivative_t);
            if (det != 0.0f && dot(projected_t, projected_t) > 0.0f) {
                t = normalize(projected_t);
                // Orient the bitangent toward decreasing V to match the normal map green channel.
                const float handedness = dot(cross(ng, t), derivative_b) < 0.0f ? 1.0f : -1.0f;
                b = cross(ng, t) * handedness;
            } else {
                // Without tangents or UVs, use a direction around world up that remains continuous away from the poles.
                const float3 axis = abs(ng.y) < 0.999f ? float3(0.0f, 1.0f, 0.0f) : float3(1.0f, 0.0f, 0.0f);
                t = normalize(cross(axis, ng));
                b = cross(ng, t);
            }
        }

        if (back) {
            t *= -1.0f;
            b *= -1.0f;
            ng *= -1.0f;
        }

        if (Computes(PbrInput::Normal) || material.NormalTexture.Slot != InvalidSlot) {
            const auto ntex = NormalMap(PbrInput::Normal, material.NormalTexture, material.NormalScale);
            return {.ng = ng, .t = t, .b = b, .n = normalize(GetNormalMapTBN(t, b, ng, material.NormalTexture.UvRotation) * ntex), .ntex = ntex};
        }
        return {.ng = ng, .t = t, .b = b, .n = ng, .ntex = float3(0.0f, 0.0f, 1.0f)};
    }
};

// Assign zero weight to disabled lobes.
struct PbrClosure {
    device const PBRMaterial *Material;
    float4 BaseColor;
    float3 V;
    NormalInfo Normal;
    float3 N;
    float NdotV, Metallic, Roughness;
    float3 SheenColor;
    float SheenRoughness;
    bool HasSheen;
    float SpecularWeight;
    float3 SpecularColor;
    float Ior;
    float Transmission, DiffuseTransmission;
    float3 DiffuseTransmissionColor;
    float Thickness;
    bool Spatial;
    float3 ScatterWeight, ScatterRadius, ScatterThrough;
    float ExitThroughput;
    float3 TransmissionTint;
    float3 TransmissionRay; // From the entry point to the exit point of the volume
    float Clearcoat, ClearcoatRoughness;
    float3 ClearcoatN;
    float ClearcoatNdotV;
    bool HasClearcoat;
    float AnisotropyStrength;
    float2 AnisotropyDirection;
    float3 AnisotropicT, AnisotropicB;
    bool HasAnisotropy;
    float Iridescence, IridescenceThickness;

    // Layering by directional albedo at the view direction, with the coat over the sheen over the metal and dielectric mix.
    float3 DiffuseWeight, DiffuseTransmissionWeight, TransmissionWeight;
    float3 SpecularF0, SpecularF90, SpecularAlbedo; // The base GGX lobe, with its weight and multiple scattering
    float3 SheenWeight;
    float SheenAlpha, SheenAlbedo; // The directional albedo of the sheen lobe before its weight
    float CoatScale, CoatIor, CoatAlbedo;
    float2 CoatAlpha;
    float3 CoatT;
    float3 Dielectric, Conductor, Eta, Extinction;
    float3 BaseFilm, MetalFilm;
    pbrlib::FresnelData BaseFilmData, MetalFilmData;
    pbrlib::Volume Medium;
    float VolumeDistance, Opacity, DiffuseRoughness;
    float3 EonWeight, OrenWeight;
    const thread PbrContext *Surface;
    bool HasSurface() const { return EnableMaterialXSurface && Surface; }
    bool OpenPbr;
    EonLobe Eon;
    float3 SpecularF82;
    float2 AnisotropicAlpha; // The GGX alphas along the anisotropy direction and across it
    bool HasFuzz;
    float3 FuzzWeight;
    FuzzLobe Fuzz;
    float3 Emission;
};

// Use anisotropy for the front/back split without rescaling the MaterialX diffusion profile.
inline float3 DiffuseThrough(float distance, float3 radius, float g) {
    const float3 transport = max(radius, 0.f) / max(1.f - clamp(g, -1.f, 1.f), 1e-5f);
    return transport / max(transport + max(distance, 0.f), 1e-6f);
}

// Only the selected object's triangles bound its interior. Ignore overlapping geometry.
struct Boundary {
    float Distance;
    uint Instance, Primitive;
    float2 Barycentric;
};
inline Boundary ObjectBoundary(const thread PbrContext &ctx, const thread RayScene &rt, ray r) {
    intersection_params params;
    params.assume_geometry_type(geometry_type::triangle);
    params.force_opacity(forced_opacity::non_opaque);
    params.set_triangle_cull_mode(triangle_cull_mode::none);
    intersection_query<triangle_data, instancing> query;
    query.reset(r, rt.Acceleration, ~0u, params);
    Boundary hit{};
    while (query.next()) {
        const uint instance = query.get_candidate_instance_id();
        if (rt.Instances[instance].InstanceSlot != ctx.InstanceSlot) continue;
        const uint primitive = query.get_candidate_primitive_id();
        const auto triangle = ResolveRayTriangle(ctx.S, rt.Geometry(), instance, primitive);
        if (RayElementHidden(ctx.S, triangle) || triangle.Material(ctx.S) != ctx.In.MaterialIndex) continue;
        hit = {query.get_candidate_triangle_distance(), instance, primitive, query.get_candidate_triangle_barycentric_coord()};
        query.commit_triangle_intersection();
    }
    return hit;
}
inline float InteriorDistance(const thread PbrContext &ctx, const thread RayScene *rt, float3 normal, float fallback) {
    if (!rt || ctx.InstanceSlot == InvalidOffset) return fallback;
    const auto origin = RayOrigin(ctx.In.WorldPosition, ctx.GeometricNormal, -normal);
    const float thickness = ObjectBoundary(ctx, *rt, ray{origin, -normal, 0.f, INFINITY}).Distance;
    return thickness > 0.f ? thickness : fallback;
}
struct SurfaceTerm {
    SurfaceLobeKind Kind;
    float3 N, T, B, V, Color;
    float NdotV, Roughness;
    float2 Alpha;
    float Ior, Exponent, Film, FilmIor;
    float3 Albedo, Compensation, F0, F90, F82, Eta, Extinction;
    bool Refract, Compensated;
    bool Cloth() const { return Kind == SurfaceLobeKind::Sheen || Kind == SurfaceLobeKind::Fuzz; }
    bool Glossy() const { return Kind >= SurfaceLobeKind::Sheen; }
    bool Back() const { return Kind == SurfaceLobeKind::Translucent || Refract; }
    FuzzLobe Fuzz() const { return {N, V, NdotV, Roughness}; }
    float3 Energy() const { return Color * Albedo; }
    pbrlib::FresnelData FresnelData() const {
        if (Kind == SurfaceLobeKind::Dielectric) return pbrlib::mx_init_fresnel_dielectric(Ior, Film, FilmIor);
        if (Kind == SurfaceLobeKind::Schlick) return pbrlib::mx_init_fresnel_schlick(F0, F82, F90, Exponent, Film, FilmIor);
        return pbrlib::mx_init_fresnel_conductor(Eta, Extinction, Film, FilmIor);
    }
    float3 Fresnel(float cosine) const { return pbrlib::mx_compute_fresnel(cosine, FresnelData()); }
    float Weight() const { return dot(abs(Energy()), float3(1.0f / 3)); }
    float Pdf(float3 l) const {
        if (Refract) return eevee_microfacet::bxdf_ggx_eval_refraction(N, l, V, GgxAlpha(Roughness), Ior, {0.f}, true).pdf;
        if (Cloth()) return Kind == SurfaceLobeKind::Fuzz ? Fuzz().Distribution(l) : SheenPdf(N, l);
        return Glossy() ? GgxPdf(N, V, l, GgxAlpha(Roughness)) : DiffusePdf(N, l, 0);
    }
};

// Iterate the compiled lobes in place. Keep only one lobe's angular parameters live at a time.
struct SurfaceTerms {
    device const SurfaceHeader *Header;
    device const uint *Table;
    device const float *Values, *Hit;
    float3 V, N, T, B;
    float Distance, Scale;
    bool Spatial;
    SurfaceTerms(const thread PbrClosure &cl) {
        const thread auto &ctx = *cl.Surface;
        const auto p = BindlessBuffer(MaterialPattern, ctx.S.B, ctx.S.View.PatternSlot)[ctx.In.MaterialIndex].Program;
        Header = reinterpret_cast<device const SurfaceHeader *>(BindlessBuffer(uint, ctx.S.B, ctx.S.View.PatternSlot) + p.Images.Offset) - 1;
        Table = reinterpret_cast<device const uint *>(Header) - Header->Words;
        Values = BindlessBuffer(float, ctx.S.B, p.Values.Slot) + p.Values.Offset;
        Hit = EnablePatterns && ctx.PatternWord ? BindlessBuffer(float, ctx.S.B, ctx.S.View.PatternWordSlot) + ctx.OutputWord() : nullptr;
        V = cl.V;
        Distance = cl.Thickness;
        Spatial = cl.Spatial;
        Scale = ctx.In.WorldScale;
        N = cl.Normal.ng;
        T = cl.Normal.t;
        B = cl.Normal.b;
    }
    uint Count() const { return Header->Count; }
    float3 Emission() const {
        const auto end = reinterpret_cast<device const SurfaceEmission *>(reinterpret_cast<device const SurfaceLobe *>(Header) - Count());
        float3 radiance(0);
        for (uint i = 0; i < Header->Emission; ++i) {
            const auto e = (end - Header->Emission)[i];
            radiance += Weighted(e.Factors, e.Count, Vector(e.Color), false);
        }
        return radiance;
    }
    device const float *Read(uint source) const {
        if (source & SurfaceHit) return Hit + (source ^ SurfaceHit);
        if (source & SurfaceDefault) return reinterpret_cast<device const float *>(Table + (source ^ SurfaceDefault));
        return Values + source;
    }
    float3 Vector(uint source) const {
        const auto a = Read(source);
        return float3(a[0], a[1], a[2]);
    }
    SurfaceLobe Lobe(uint i) const { return (reinterpret_cast<device const SurfaceLobe *>(Header) - Count())[i]; }
    SurfaceTerm Angular(SurfaceLobe l) const {
        SurfaceTerm t{};
        t.Refract = l.Transmission != 0 && l.Kind != SurfaceLobeKind::Subsurface;
        t.Compensated = l.Compensation != InvalidOffset && as_type<uint>(*Read(l.Compensation));
        t.Kind = l.Kind;
        float3 n = l.Normal == InvalidOffset ? N : safeNormalize(Vector(l.Normal), N);
        if (l.Kind == SurfaceLobeKind::Subsurface && l.Transmission) t.Kind = SurfaceLobeKind::Translucent;
        if (l.Kind != SurfaceLobeKind::Translucent && dot(n, V) < 0) n = -n;
        t.N = t.Kind == SurfaceLobeKind::Translucent ? -n : n;
        t.NdotV = max(dot(n, V), 1e-6f);
        t.Albedo = 1;
        t.Roughness = 0;
        if (t.Cloth()) {
            t.V = V;
            t.Roughness = saturate(*Read(l.Roughness));
            t.Albedo = t.Kind == SurfaceLobeKind::Fuzz ? ZeltnerAlbedo(t.NdotV, t.Roughness) : pbrlib::mx_imageworks_sheen_dir_albedo(t.NdotV, t.Roughness);
        } else if (t.Glossy()) {
            t.V = l.Retroreflective != InvalidOffset && as_type<uint>(*Read(l.Retroreflective)) ? reflect(-V, n) : V;
            const float3 x = l.Tangent == InvalidOffset ? T : Vector(l.Tangent);
            t.T = safeNormalize(x - n * dot(x, n), safeNormalize(cross(B, n), T));
            t.B = cross(n, t.T);
            const auto a = Read(l.Roughness);
            t.Alpha = clamp(float2(a[0], a[1]), 1e-6f, 1.0f);
            const float alpha = sqrt(t.Alpha.x * t.Alpha.y);
            t.Roughness = sqrt(alpha);
            t.F90 = float3(1);
            if (t.Kind == SurfaceLobeKind::Dielectric) {
                t.Ior = max(1e-6f, *Read(l.Ior));
                t.F0 = float3(pbrlib::mx_ior_to_f0(t.Ior));
            } else if (t.Kind == SurfaceLobeKind::Conductor) {
                t.Eta = max(Vector(l.Color), 0.f);
                t.Extinction = max(Vector(l.Extinction), 0.f);
                t.F0 = t.Fresnel(1.f);
            } else {
                t.F0 = saturate(Vector(l.Color));
                t.F90 = saturate(Vector(l.Color90));
                t.Exponent = max(*Read(l.Exponent), 0.f);
                t.Ior = pbrlib::mx_f0_to_ior(dot(t.F0, float3(1.f / 3)));
                t.F82 = max(Vector(l.Color82), 0.f);
            }
            if (l.Film != InvalidOffset) {
                t.Film = *Read(l.Film);
                t.FilmIor = *Read(l.FilmIor);
            }
            const auto fd = t.FresnelData();
            t.Compensation = pbrlib::mx_ggx_energy_compensation(t.NdotV, alpha, fd);
            t.Albedo = pbrlib::mx_ggx_dir_albedo(t.NdotV, alpha, fd) * t.Compensation;
            if (t.Refract) t.Albedo = saturate(1.f - t.Albedo);
        } else if (l.Roughness != InvalidOffset) {
            t.Roughness = *Read(l.Roughness);
            if (t.Compensated) {
                t.Albedo = PrepareEon(Vector(l.Color), t.Roughness, t.NdotV).Albedo;
                return t;
            }
            t.Albedo = pbrlib::mx_oren_nayar_diffuse_dir_albedo(t.NdotV, t.Roughness);
        }
        return t;
    }
    float Coat(uint i) const {
        const auto l = Lobe(i);
        const float weight = max(*Read(l.Weight), 0.f);
        if (l.Kind < SurfaceLobeKind::Sheen || l.Kind == SurfaceLobeKind::Conductor) return 1.f - weight;
        const auto t = Angular(l);
        if (t.Cloth()) return 1.f - weight * t.Albedo.x;
        using namespace pbrlib;
        const ClosureData data{CLOSURE_TYPE_INDIRECT, {}, t.V, t.N};
        BSDF b;
        if (t.Kind == SurfaceLobeKind::Dielectric)
            mx_dielectric_bsdf(data, weight, 1, t.Ior, t.Alpha, false, t.Film, t.FilmIor, t.N, t.T, 0, 0, b);
        else mx_generalized_schlick_bsdf(data, weight, t.F0, t.F82, t.F90, t.Exponent, t.Alpha, false, t.Film, t.FilmIor, t.N, t.T, 0, 0, b);
        return b.throughput.x;
    }
    // Keep composite coat attenuation out of the register footprint of ordinary lobes.
    __attribute__((noinline)) float Filter(uint offset) const {
        float live[32];
        uint n = 0;
        const uint end = offset + 1 + Table[offset];
        for (uint j = offset + 1; j < end; j += 2) {
            const auto kind = SurfaceFilter(Table[j] & 255);
            const uint arg = Table[j + 1];
            if (kind == SurfaceFilter::Lobe) live[n++] = Coat(arg);
            else if (kind == SurfaceFilter::Clear || kind == SurfaceFilter::Opaque) live[n++] = float(kind == SurfaceFilter::Clear);
            else {
                const float b = live[--n], a = live[n - 1];
                using namespace pbrlib;
                const BSDF left{0, a}, right{0, b};
                BSDF result;
                if (kind == SurfaceFilter::Add) mx_add_bsdf({}, left, right, result);
                else if (kind == SurfaceFilter::Layer) mx_layer_bsdf({}, left, right, result);
                else if (Table[j] >> 8) mx_mix_bsdf({}, right, left, *Read(arg), result);
                else mx_mix_bsdf({}, left, right, *Read(arg), result);
                live[n - 1] = result.throughput.x;
            }
        }
        return live[0];
    }
    float3 Weighted(uint offset, uint count, float3 color, bool transmission) const {
        const auto factors = reinterpret_cast<device const SurfaceFactor *>(Table + offset);
        for (uint j = 0; j < count; ++j) {
            const auto f = factors[j];
            if (f.Kind == SurfaceFactorKind::Schlick) {
                const auto s = *reinterpret_cast<device const SurfaceSchlick *>(Table + f.Source);
                color *= pbrlib::mx_fresnel_schlick(abs(dot(N, V)), Vector(s.Color0), Vector(s.Color90), *Read(s.Exponent));
            } else if (f.Kind == SurfaceFactorKind::Medium) {
                if (transmission) {
                    const float3 sigma = Vector(Table[f.Source]) + Vector(Table[f.Source + 1]) * (1.f - *Read(Table[f.Source + 2]));
                    color *= exp(-max(sigma, 0.f) * Distance);
                }
            } else if (f.Kind == SurfaceFactorKind::Coat) color *= Coat(f.Source);
            else if (f.Kind == SurfaceFactorKind::Filter) color *= Filter(f.Source);
            else if (f.Kind == SurfaceFactorKind::Color) color *= saturate(Vector(f.Source));
            else if (f.Kind == SurfaceFactorKind::EmissionColor) color *= Vector(f.Source);
            else if (f.Kind == SurfaceFactorKind::EmissionScale) color *= *Read(f.Source);
            else {
                const float w = *Read(f.Source);
                color *= f.Kind == SurfaceFactorKind::Scalar ? saturate(w) : f.Kind == SurfaceFactorKind::Mix ? w :
                                                                                                                1 - w;
            }
        }
        return color;
    }
    float3 Radius(SurfaceLobe l) const { return Vector(l.Radius) * Scale; }
    SurfaceTerm Get(uint i, bool spatial = false) const {
        const auto l = Lobe(i);
        auto t = Angular(l);
        const float3 color = t.Compensated || l.Kind == SurfaceLobeKind::Schlick || l.Kind == SurfaceLobeKind::Conductor ? float3(1) : Vector(l.Color);
        const float3 base = (t.Glossy() ? max(color, 0.f) : color) * max(*Read(l.Weight), 0.f);
        t.Color = Weighted(l.Factors, l.Count, base, t.Refract);
        if (l.Kind == SurfaceLobeKind::Subsurface) {
            const float3 radius = Radius(l);
            if (Spatial) t.Color = select(float3(0), t.Color, (radius > 0.f) == bool3(spatial));
            if (!spatial) {
                const float3 through = DiffuseThrough(Distance, radius, *Read(l.Anisotropy));
                t.Color *= l.Transmission ? through : 1.f - through;
            }
        }
        return t;
    }
};

// The library supplies the response to unit illumination. Retain distinct angular functions
// for direct lights, but one integrated weight per sampling distribution for area and image lights.
template<bool Coat, bool Metal>
__attribute__((always_inline)) inline void AddReflection(thread PbrClosure &cl, float3 response, float2 alpha, pbrlib::FresnelData fd) {
    using namespace pbrlib;
    const float nv = max(Coat ? cl.ClearcoatNdotV : cl.NdotV, 1e-6f);
    const float width = mx_average_alpha(clamp(alpha, 1e-6f, 1.f));
    if constexpr (Coat) {
        cl.CoatAlpha = alpha;
        cl.CoatAlbedo = response.x * mx_ggx_dir_albedo(nv, width, fd).x;
        cl.CoatScale = response.x;
        cl.CoatIor = fd.model == FRESNEL_MODEL_DIELECTRIC ? fd.ior.x : fd.F0.x;
        return;
    }
    cl.AnisotropicAlpha = alpha;
    if (EnableIridescence && fd.airy) {
        if (any(response > 0.f)) {
            cl.SpecularAlbedo += response * mx_ggx_dir_albedo(nv, width, fd);
            if constexpr (Metal) {
                cl.MetalFilm = response;
                cl.MetalFilmData = fd;
            } else {
                cl.BaseFilm = response;
                cl.BaseFilmData = fd;
            }
        }
        return;
    }
    cl.SpecularAlbedo += response * mx_ggx_dir_albedo(nv, width, fd);
    if (fd.model == FRESNEL_MODEL_DIELECTRIC) {
        cl.Dielectric += response;
    } else if (fd.model == FRESNEL_MODEL_CONDUCTOR) {
        cl.Conductor = response;
        cl.Eta = fd.ior;
        cl.Extinction = fd.extinction;
    } else {
        cl.SpecularF0 += response * fd.F0;
        cl.SpecularF90 += response * fd.F90;
        if (EnableMetalTint && cl.OpenPbr) cl.SpecularF82 = fd.F82;
    }
}
__attribute__((always_inline)) inline float3 ReflectionFresnel(const thread PbrClosure &cl, float cosine) {
    using namespace pbrlib;
    float3 value = EnableMetalTint && cl.OpenPbr ?
        mx_fresnel_hoffman_schlick(cosine, mx_init_fresnel_schlick(cl.SpecularF0, cl.SpecularF82, cl.SpecularF90, 5, 0, 1)) :
        mx_fresnel_schlick(cosine, cl.SpecularF0, cl.SpecularF90);
    if (EnableOpenPbr && cl.OpenPbr) value += cl.Dielectric * mx_fresnel_dielectric(cosine, cl.Ior);
    if (EnableUsdPreview && any(cl.Conductor > 0.f)) value += cl.Conductor * mx_fresnel_conductor(cosine, cl.Eta, cl.Extinction);
    if (EnableIridescence && cl.Iridescence > 0.f) {
        if (any(cl.BaseFilm > 0.f)) value += cl.BaseFilm * mx_fresnel_airy(cosine, cl.BaseFilmData);
        if (any(cl.MetalFilm > 0.f)) value += cl.MetalFilm * mx_fresnel_airy(cosine, cl.MetalFilmData);
    }
    return value;
}
__attribute__((always_inline)) inline void AddDiffuse(thread PbrClosure &cl, float3 response, float3 color, float roughness, bool compensated) {
    cl.DiffuseWeight += response;
    if (!EnableDiffuseRoughness || roughness <= 0.f) return;
    cl.DiffuseRoughness = roughness;
    if (compensated) {
        cl.Eon = PrepareEon(color, roughness, cl.NdotV);
        cl.EonWeight = response;
    } else cl.OrenWeight = response;
}
__attribute__((always_inline)) inline void AddSubsurface(thread PbrClosure &cl, float3 weight, float3 radius, float g) {
    if (!EnableDiffuseTrans || !any(weight > 0.f)) return;
    const float3 through = DiffuseThrough(cl.Thickness, radius, g);
    if (cl.Spatial) {
        cl.ScatterRadius = radius;
        cl.ScatterThrough = through;
        cl.ScatterWeight = select(float3(0), weight, radius > 0.f);
        weight -= cl.ScatterWeight;
    }
    cl.DiffuseWeight += weight * (1.f - through);
    cl.DiffuseTransmissionWeight += weight * through;
}
__attribute__((always_inline)) inline void AddSheen(thread PbrClosure &cl, float3 response, float roughness, int mode) {
    if (mode == 1) {
        cl.HasFuzz = EnableFuzz && any(response > 0.f);
        if (cl.HasFuzz) {
            cl.Fuzz = {cl.N, cl.V, cl.NdotV, roughness};
            cl.FuzzWeight = response;
        }
    } else {
        cl.HasSheen = EnableSheen && any(response > 0.f);
        if (cl.HasSheen) {
            cl.SheenAlpha = roughness;
            cl.SheenAlbedo = pbrlib::mx_imageworks_sheen_dir_albedo(cl.NdotV, roughness);
            cl.SheenWeight = response;
        }
    }
}
#include "SurfaceGraphs.h"

// Inline each integrator's parts to compile as one function.
// Pass the bound view directly for faster access than through the scene.

// Shades a surface that takes no lighting: a colored point or line, a point or line without a normal, or an unlit material.
// Returns false for a lit surface, with its base color in `base_color`.
// Initialize both outputs on every path to prevent run-to-run variation from uninitialized stack bytes.
// Raster shading culls back faces, points outside their disk and alpha-masked surface points.
// A fragment discards them and continues so neighboring texture-gradient calculations remain valid at masked edges.
// A listed fragment returns them unlit without coverage.
template<bool Fragment, bool Culls = Fragment>
__attribute__((always_inline)) inline bool ShadeUnlit(const thread Scene &scene, constant SceneViewUBO &view, const thread PbrContext &ctx, uint topology, float2 point_coord, thread float4 &base_color, thread float4 &unlit) {
    base_color = unlit = float4(0.0f);
    const thread MeshVaryings &in = ctx.In;
    if constexpr (Culls)
        if (topology == uint(MeshPrimitiveTopology::Point) && length(point_coord - float2(0.5f)) > 0.5f) {
            if constexpr (Fragment) discard_fragment();
            else return true;
        }

    if (topology != uint(MeshPrimitiveTopology::Triangle) && in.Color.a > 0.0f && (!EnableDebug || view.DebugChannel == DebugChannel::None)) {
        unlit = float4(in.Color.rgb, 1.0f);
        return true;
    }

    device const PBRMaterial &material = scene.Materials(view.MaterialSlot)[in.MaterialIndex];
    const float3 world_normal = ShadingWorldNormal(in);
    if constexpr (Culls)
        if (!ctx.Secondary && CullBackfaces(view, material.DoubleSided) && !IsFrontFacing(scene, world_normal, in.WorldPosition)) {
            if constexpr (Fragment) discard_fragment();
            else return true;
        }

    base_color = float4(material.BaseColorFactor);
    if (!ReadsChannels) {
        if (material.BaseColorTexture.Slot != InvalidSlot) base_color *= ctx.SampleTexture(material.BaseColorTexture);
    } else {
        const bool colored = material.BaseColorTexture.Slot != InvalidSlot;
        const float4 texel = colored ? ctx.SampleTexture(material.BaseColorTexture) : float4(1.0f);
        base_color.rgb *= texel.rgb;
        if (material.AlphaMode != MaterialAlphaMode::Opaque && material.OpacityTexture.Texture.Slot != InvalidSlot) base_color.a *= ctx.ChannelBeside(material.OpacityTexture, material.BaseColorTexture, colored, texel);
    }
    if (ctx.Computes(PbrInput::BaseColor)) base_color.rgb = ctx.Computed3(PbrInput::BaseColor);
    if (ctx.Computes(PbrInput::Alpha)) base_color.a = ctx.Computed(PbrInput::Alpha);
    base_color *= in.VertexColor;
    if (material.AlphaMode == MaterialAlphaMode::Blend) base_color.a = saturate(base_color.a);
    else if (material.AlphaMode == MaterialAlphaMode::Mask) {
        // Raster can reject the fragment here. Ray lighting needs the binary coverage
        // of a computed mask to continue through the hole to the next surface.
        if constexpr (Culls) {
            if (base_color.a < material.AlphaCutoff) {
                if constexpr (Fragment) discard_fragment();
                else return true;
            }
            base_color.a = 1.f;
        } else base_color.a = EnablePatterns && DeferredMask(material) ? step(material.AlphaCutoff, base_color.a) : 1.f;
    } else base_color.a = 1.f;

    const bool no_normal = topology != uint(MeshPrimitiveTopology::Triangle) && dot(world_normal, world_normal) < 1e-12f;
    if (UnlitOnly || no_normal || (UnlitSurface(material) && (!EnableDebug || view.DebugChannel == DebugChannel::None))) {
        float3 color = base_color.rgb;
        if (no_normal) {
            float3 emissive = float3(material.EmissiveFactor) * (UsesPreview(material) ? 1.f : ctx.Value(PbrInput::EmissiveStrength, material.EmissiveStrength));
            if (material.EmissiveTexture.Slot != InvalidSlot) emissive *= ctx.SampleTexture(material.EmissiveTexture).rgb;
            color += emissive;
        }
        unlit = TransmissionPrepass || ctx.Secondary ? float4(color, base_color.a) : float4(color * view.Exposure, base_color.a);
        return true;
    }
    return false;
}

// Use raster gradients for fragment evaluation.
template<bool Fragment, bool Glass = false>
__attribute__((always_inline)) inline PbrClosure EvaluatePbrMaterial(const thread Scene &scene, constant SceneViewUBO &view, const thread PbrContext &ctx, float4 base_color, texture2d_array<float> lut, const thread RayScene *rt = nullptr) {
    const thread MeshVaryings &in = ctx.In;
    device const PBRMaterial &material = scene.Materials(view.MaterialSlot)[in.MaterialIndex];
    PbrClosure cl{};
    cl.Material = &material;
    cl.Spatial = rt && ctx.InstanceSlot != InvalidOffset && (EnableMaterialXSurface || (EnableOpenPbr && EnableDiffuseTrans));
    cl.BaseColor = base_color;
    cl.Opacity = base_color.a;

    const float3 v = ctx.ViewDirection();
    const NormalInfo normal_info = ctx.GetNormalInfo<Fragment>(material);
    const float3 n = normal_info.n;
    cl.V = v;
    cl.Normal = normal_info;
    cl.N = n;
    cl.NdotV = clampedDot(n, v);

    if (EnableLayeredBase && ctx.Compiled(FusedBase)) {
        cl.Surface = &ctx;
        const SurfaceTerms terms(cl);
        const auto inputs = reinterpret_cast<device const SurfaceBase *>(terms.Header)[-1];
        cl.Surface = nullptr;
        cl.BaseColor.rgb = terms.Vector(inputs.Color);
        cl.Metallic = inputs.Metal == InvalidOffset ? 0.f : saturate(*terms.Read(inputs.Metal));
        const float width = *terms.Read(inputs.Roughness);
        cl.Roughness = inputs.Perceptual ? saturate(width) : sqrt(clamp(width, 1e-6f, 1.f));
        cl.SpecularWeight = 1;
        cl.SpecularColor = saturate(terms.Vector(inputs.F0));
        surfaces::gltf_pbr<true>(cl, ctx, 0);
        return cl;
    }
    if (ctx.Distribution()) {
        cl.Surface = &ctx;
        cl.BaseColor.rgb = 0;
        cl.Roughness = 1;
        if (SurfaceTerms(cl).Header->Medium) cl.Thickness = InteriorDistance(ctx, rt, normal_info.ng, ctx.In.WorldScale);
        const SurfaceTerms terms(cl);
        for (uint i = 0; i < terms.Count(); ++i) {
            const auto t = terms.Get(i);
            if (t.Glossy()) {
                cl.SpecularAlbedo += abs(t.Energy());
                if (t.Weight() > 0) cl.Roughness = min(cl.Roughness, t.Roughness);
            } else if (t.Back()) {
                cl.DiffuseTransmission = 1;
                cl.DiffuseTransmissionWeight += abs(t.Energy());
            } else {
                cl.BaseColor.rgb += t.Color;
                cl.DiffuseWeight += abs(t.Energy());
            }
        }
        return cl;
    }

    const float2 mr = clamp(ctx.MetallicRoughness(material), 0.0f, 1.0f);
    const bool preview = UsesPreview(material);
    const bool specular_workflow = preview && material.SpecularWorkflow;
    cl.Metallic = specular_workflow ? 0.f : mr.x;
    cl.Roughness = mr.y;
    const bool open_pbr = UsesOpenPbr(material);
    cl.OpenPbr = open_pbr;

    if (EnableSheen || EnableFuzz) {
        cl.SheenColor = ctx.Value(PbrInput::SheenColor, float3(material.Sheen.ColorFactor), material.Sheen.ColorTexture);
        cl.SheenRoughness = clamp(material.Sheen.RoughnessFactor, 0.0f, 1.0f);
        if (ctx.Samples(material.Sheen.RoughnessTexture, PbrInput::SheenRoughness)) cl.SheenRoughness *= ctx.SampleChannel(material.Sheen.RoughnessTexture, ColorChannel::Alpha);
        if (ctx.Computes(PbrInput::SheenRoughness)) cl.SheenRoughness = clamp(ctx.Computed(PbrInput::SheenRoughness), 0.0f, 1.0f);
    }

    const float4 specular = ctx.SpecularColorStrength(material);
    cl.Ior = ctx.Ior(material);
    cl.SpecularWeight = preview ? 1.f : specular.a;
    cl.SpecularColor = specular.rgb;

    cl.Transmission = EnableTransmission && !preview && (Glass || !ctx.Opaque) ? ctx.Value(PbrInput::Transmission, material.Transmission.Factor, material.Transmission.Texture, ColorChannel::Red) : 0.0f;
    // The transmission prepass drops transmissive fragments so it captures the opaque geometry behind them.
    if constexpr (Fragment)
        if (TransmissionPrepass && cl.Transmission > 0.0f) discard_fragment();
    if (EnableDiffuseTrans && !open_pbr && !preview) {
        cl.DiffuseTransmission = ctx.Value(PbrInput::DiffuseTransmission, material.DiffuseTransmission.Factor, material.DiffuseTransmission.Texture, ColorChannel::Alpha);
        cl.DiffuseTransmissionColor = ctx.Value(PbrInput::DiffuseTransmissionColor, float3(material.DiffuseTransmission.ColorFactor), material.DiffuseTransmission.ColorTexture);
    }
    // KHR_materials_volume thickness converts from model to world space for Beer's law.
    cl.Thickness = ctx.Thickness(material);
    if (EnableDiffuseTrans && open_pbr && cl.Thickness > 0.f && ctx.Value(PbrInput::SubsurfaceWeight, material.OpenPbr.SubsurfaceWeight) > 0.f)
        cl.Thickness = InteriorDistance(ctx, rt, normal_info.ng, cl.Thickness);

    cl.ClearcoatN = normal_info.ng;
    if (EnableClearcoat) {
        cl.Clearcoat = ctx.Value(PbrInput::Clearcoat, material.Clearcoat.Factor, material.Clearcoat.Texture, ColorChannel::Red);
        cl.ClearcoatRoughness = saturate(ctx.Value(PbrInput::ClearcoatRoughness, saturate(material.Clearcoat.RoughnessFactor), material.Clearcoat.RoughnessTexture, ColorChannel::Green));
        if (preview) cl.ClearcoatN = cl.N;
        else if (TangentFrame && (ctx.Computes(PbrInput::ClearcoatNormal) || material.Clearcoat.NormalTexture.Slot != InvalidSlot)) {
            const auto ntex = ctx.NormalMap(PbrInput::ClearcoatNormal, material.Clearcoat.NormalTexture, material.Clearcoat.NormalScale);
            cl.ClearcoatN = normalize(GetNormalMapTBN(normal_info.t, normal_info.b, normal_info.ng, material.Clearcoat.NormalTexture.UvRotation) * ntex);
        }
        cl.ClearcoatNdotV = clampedDot(cl.ClearcoatN, v);
    }
    cl.HasClearcoat = EnableClearcoat && cl.Clearcoat > 0.0f;
    if (EnableAnisotropy && open_pbr && cl.HasClearcoat) {
        const auto tangent = ctx.Value(PbrInput::CoatTangent, normal_info.t);
        cl.CoatT = safeNormalize(tangent - cl.ClearcoatN * dot(tangent, cl.ClearcoatN), normal_info.t);
    }
    cl.AnisotropyDirection = float2(1.0f, 0.0f);
    if (EnableAnisotropy) {
        cl.AnisotropyStrength = material.Anisotropy.Strength;
        cl.AnisotropyDirection = float2(cos(material.Anisotropy.Rotation), sin(material.Anisotropy.Rotation));
        if (ctx.Samples(material.Anisotropy.Texture, PbrInput::AnisotropyRotation) || ctx.Samples(material.Anisotropy.Texture, PbrInput::AnisotropyStrength)) {
            const float3 anisotropySample = ctx.SampleTexture(material.Anisotropy.Texture).rgb;
            const float2 texDir = anisotropySample.xy * 2.0f - float2(1.0f);
            const float2 dir = cl.AnisotropyDirection;
            if (dot(texDir, texDir) > 0.f) cl.AnisotropyDirection = normalize(float2x2(float2(dir.x, dir.y), float2(-dir.y, dir.x)) * texDir);
            cl.AnisotropyStrength *= anisotropySample.z;
        }
        if (ctx.Computes(PbrInput::AnisotropyRotation)) {
            const float rotation = ctx.Computed(PbrInput::AnisotropyRotation);
            cl.AnisotropyDirection = float2(cos(rotation), sin(rotation));
        }
        if (ctx.Computes(PbrInput::AnisotropyStrength)) cl.AnisotropyStrength = ctx.Computed(PbrInput::AnisotropyStrength);
        cl.AnisotropyStrength = clamp(cl.AnisotropyStrength, 0.0f, 1.0f);
        // AnisotropicB uses the geometric normal to match the reference implementation.
        cl.AnisotropicT = normalize(float3x3(normal_info.t, normal_info.b, normal_info.n) * float3(cl.AnisotropyDirection, 0.0f));
        if (ctx.Computes(PbrInput::Tangent)) {
            const auto t = ctx.Computed3(PbrInput::Tangent);
            cl.AnisotropicT = safeNormalize(t - n * dot(t, n), cl.AnisotropicT);
        }
        cl.AnisotropicB = cross(normal_info.ng, cl.AnisotropicT);
    }
    cl.HasAnisotropy = EnableAnisotropy && !preview && cl.AnisotropyStrength > 0.0f;
    if (EnableIridescence && !preview) {
        const float2 film = ctx.ThinFilm(material);
        cl.Iridescence = film.x;
        cl.IridescenceThickness = film.x > 0.f ? film.y : 0.f;
    }
    const float3 emission = ctx.Value(PbrInput::Emissive, float3(material.EmissiveFactor), material.EmissiveTexture);
    if (open_pbr) {
        cl.VolumeDistance = Glass ? 0.f : cl.Thickness;
        surfaces::open_pbr_surface(cl, ctx, emission);
        cl.Roughness = sqrt(pbrlib::mx_average_alpha(cl.AnisotropicAlpha));
        if (!Glass && EnableDiffuseTrans && cl.Transmission > 0.f && cl.Thickness > 0.f) {
            const float3 remaining = Unscattered(cl.Medium.Scattering, cl.Medium.Anisotropy, cl.Thickness);
            const auto scattered = cl.TransmissionWeight * (1.f - remaining);
            cl.TransmissionWeight *= remaining;
            cl.DiffuseTransmissionWeight += scattered * (.5f + .5f * cl.Medium.Anisotropy);
            cl.DiffuseWeight += scattered * (.5f - .5f * cl.Medium.Anisotropy);
        }
        cl.DiffuseTransmission = any(cl.DiffuseTransmissionWeight > 0.f) ? 1.f : 0.f;
    } else if (preview) {
        surfaces::UsdPreviewSurface(cl, ctx, emission);
    } else {
        surfaces::gltf_pbr(cl, ctx, emission);
        if (!Glass && (cl.Transmission > 0.f || cl.DiffuseTransmission > 0.f)) {
            const auto attenuation = applyVolumeAttenuation(float3(1), cl.Thickness, ctx.Value(PbrInput::AttenuationColor, float3(material.Volume.AttenuationColor)), ctx.Value(PbrInput::AttenuationDistance, material.Volume.AttenuationDistance));
            cl.DiffuseTransmissionWeight *= attenuation;
            cl.TransmissionWeight *= attenuation;
        }
    }
    if (cl.Transmission > 0.f) cl.TransmissionRay = safeNormalize(refract(-v, n, 1.f / cl.Ior), -n) * cl.Thickness;
    return cl;
}
