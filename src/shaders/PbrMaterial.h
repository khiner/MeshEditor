#pragma once
// Adapted from KhronosGroup/glTF-Sample-Renderer.
#include "PbrLobes.h"
#include "SceneUBO.metal"
#include "gpu/MaterialPattern.h"
#include "gpu/PbrFeature.h"

constant bool TiledLights [[function_constant(uint(PbrFeature::TiledLights))]];
constant bool EnableSceneLights [[function_constant(uint(PbrFeature::SceneLights))]];
constant bool EnableAreaLights [[function_constant(uint(PbrFeature::AreaLights))]];
constant bool EmitterSampling [[function_constant(uint(PbrFeature::EmitterSampling))]];
constant bool EnableLightLinks [[function_constant(uint(PbrFeature::LightLinks))]];
constant bool EnableShadows [[function_constant(uint(PbrFeature::Shadows))]];
constant bool FilterShadows [[function_constant(uint(PbrFeature::FilteredShadows))]];
constant bool MultipleShadowSamples [[function_constant(uint(PbrFeature::MultipleShadowSamples))]];
constant bool OpaqueShadows [[function_constant(uint(PbrFeature::OpaqueShadows))]];
constant bool CullShadowBackfaces [[function_constant(uint(PbrFeature::CullShadowBackfaces))]];
constant bool EnableTransmission [[function_constant(uint(PbrFeature::Transmission))]];
constant bool EnableDiffuseTrans [[function_constant(uint(PbrFeature::DiffuseTrans))]];
constant bool EnableClearcoat [[function_constant(uint(PbrFeature::Clearcoat))]];
constant bool EnableSheen [[function_constant(uint(PbrFeature::Sheen))]];
constant bool EnableAnisotropy [[function_constant(uint(PbrFeature::Anisotropy))]];
constant bool EnableDiffuseRoughness [[function_constant(uint(PbrFeature::DiffuseRoughness))]];
constant bool EnableMetalTint [[function_constant(uint(PbrFeature::MetalTint))]];
constant bool EnableFuzz [[function_constant(uint(PbrFeature::Fuzz))]];
constant bool TransmissionPrepass [[function_constant(uint(PbrFeature::TransmissionPrepass))]];
constant bool NonTriangleTopology [[function_constant(uint(PbrFeature::NonTriangleTopology))]];

constant bool EnableOpaqueReceiver [[function_constant(uint(PbrFeature::OpaqueReceiver))]];
constant bool TraceDiffuse [[function_constant(uint(PbrFeature::TraceDiffuse))]];
constant bool PreparePrimary [[function_constant(uint(PbrFeature::PreparePrimary))]];
constant bool TraceReflections [[function_constant(uint(PbrFeature::TraceReflections))]];
constant bool EnableMaterialXSurface [[function_constant(uint(PbrFeature::MaterialXSurface))]];
constant bool EnablePatterns [[function_constant(uint(PbrFeature::Patterns))]];
constant bool PatternResume [[function_constant(uint(PbrFeature::PatternResume))]];

// TransmissionPrepass omits transmission materials and exposure to prevent attachment self-sampling.

struct NormalInfo {
    float3 ng;
    float3 t;
    float3 b;
    float3 n;
    float3 ntex;
};

inline float clampedDot(float3 x, float3 y) { return clamp(dot(x, y), 0.0f, 1.0f); }

// An attenuation distance of zero or less means no attenuation.
inline float3 applyVolumeAttenuation(float3 radiance, float dist, float3 attenuation_color, float attenuation_distance) {
    if (attenuation_distance <= 0.0f) return radiance;
    return pow(attenuation_color, float3(dist / attenuation_distance)) * radiance;
}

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

    // The link cell bit of the surface's instance, or zero outside every link cell.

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

    uint MaterialPatternInputs() const { return BindlessBuffer(MaterialPattern, S.B, S.View.PatternSlot)[In.MaterialIndex].Inputs; }
    bool Computes(PbrInput input) const { return EnablePatterns && PatternWord != 0u && ((MaterialPatternInputs() >> uint(input)) & 1u) != 0u; }
    bool Distribution() const {
        if (!EnableMaterialXSurface) return false;
        const auto pattern = BindlessBuffer(MaterialPattern, S.B, S.View.PatternSlot)[In.MaterialIndex];
        return (pattern.Inputs & DistributionInputs) && (!pattern.Words || PatternWord);
    }
    device const float *PatternValue(PbrInput input) const { return BindlessBuffer(float, S.B, S.View.PatternWordSlot) + PatternWord + PbrInputWord(MaterialPatternInputs(), input); }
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
    bool Samples(TextureInfo tex, PbrInput input) const { return tex.Slot != InvalidSlot && !Computes(input); }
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

    float4 SpecularColorStrength(device const PBRMaterial &m) const {
        float4 specular(float3(m.Specular.ColorFactor), m.Specular.Factor);
        if (Samples(m.Specular.ColorTexture, PbrInput::SpecularColor)) specular.rgb *= SampleTexture(m.Specular.ColorTexture).rgb;
        if (Samples(m.Specular.Texture, PbrInput::Specular)) specular.a *= SampleChannel(m.Specular.Texture, ColorChannel::Alpha);
        if (Computes(PbrInput::SpecularColor)) specular.rgb = Computed3(PbrInput::SpecularColor);
        if (Computes(PbrInput::Specular)) specular.a = Computed(PbrInput::Specular);
        return specular;
    }

    // Use nanometers for film thickness and zero weight for films of zero thickness.
    float2 ThinFilm(device const PBRMaterial &m) const {
        float weight = m.Iridescence.Factor;
        if (Samples(m.Iridescence.Texture, PbrInput::Iridescence)) weight *= SampleChannel(m.Iridescence.Texture, ColorChannel::Red);
        if (Computes(PbrInput::Iridescence)) weight = Computed(PbrInput::Iridescence);
        float thickness = m.Iridescence.ThicknessMaximum;
        if (Computes(PbrInput::IridescenceThickness)) {
            thickness = Computed(PbrInput::IridescenceThickness);
        } else if (m.Iridescence.ThicknessTexture.Texture.Slot != InvalidSlot) {
            thickness = mix(m.Iridescence.ThicknessMinimum, m.Iridescence.ThicknessMaximum, SampleChannel(m.Iridescence.ThicknessTexture, ColorChannel::Green));
        }
        return ThinFilmOf(m, weight, thickness);
    }

    float Transmission(device const PBRMaterial &m) const {
        float transmission = m.Transmission.Factor;
        if (m.Transmission.Texture.Texture.Slot != InvalidSlot) transmission *= SampleChannel(m.Transmission.Texture, ColorChannel::Red);
        return transmission;
    }
    float Ior(device const PBRMaterial &m) const { return Computes(PbrInput::Ior) ? Computed(PbrInput::Ior) : m.Ior; }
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
        if (m.OcclusionTexture.Texture.Slot == InvalidSlot) return {1.0f, 1.0f};
        const float occlusion = SampleChannel(m.OcclusionTexture, ColorChannel::Red);
        return {occlusion, 1.0f + m.OcclusionStrength * (occlusion - 1.0f)};
    }

    template<bool Raster> NormalInfo GetNormalInfo(device const PBRMaterial &material) const {
        const float2 uv = RayUv(In, material.NormalTexture.TexCoord);
        float3 ng = normalize(ShadingWorldNormal(In));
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

        if (Raster ? !IsFrontFacing(S, ng, In.WorldPosition) : dot(ng, ViewDirection()) < 0.0f) {
            t *= -1.0f;
            b *= -1.0f;
            ng *= -1.0f;
        }

        if (Computes(PbrInput::Normal)) {
            const float3 ntex = normalize(Computed3(PbrInput::Normal));
            return {.ng = ng, .t = t, .b = b, .n = normalize(GetNormalMapTBN(t, b, ng, material.NormalTexture.UvRotation) * ntex), .ntex = ntex};
        }
        if (material.NormalTexture.Slot != InvalidSlot) {
            float3 ntex = SampleTexture(material.NormalTexture).rgb * 2.0f - float3(1.0f);
            ntex *= float3(float2(material.NormalScale), 1.0f);
            ntex = normalize(ntex);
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
    float CoatF0, CoatF90, CoatAlbedo; // The coat GGX lobe, with its weight and multiple scattering
    float CoatThroughput; // The part of the light the coat passes to the layers beneath, including emission

    const thread PbrContext *Surface;
    bool HasSurface() const { return EnableMaterialXSurface && Surface; }
    bool OpenPbr;
    EonLobe Eon;
    float3 SpecularF82; // The F82-tint coefficient of the base GGX lobe, with its weight and multiple scattering
    float2 AnisotropicAlpha; // The GGX alphas along the anisotropy direction and across it
    bool HasFuzz;
    float3 FuzzWeight;
    float FuzzAlbedo;
    FuzzLobe Fuzz;
    float3 EmissionTint; // The part of the emission the coat passes
};

// Iterate the compiled lobes in place. Keep only one lobe's angular parameters live at a time.
struct SurfaceTerm {
    SurfaceLobeKind Kind;
    float3 N, T, B, Color;
    float NdotV, Roughness;
    float2 Alpha;
    float Ior, Albedo, MultipleScatter;

    bool Glossy() const { return Kind == SurfaceLobeKind::Dielectric; }
    bool Back() const { return Kind == SurfaceLobeKind::Translucent; }
    float Compensation(float f) const { return 1 + f * MultipleScatter; }
    float Directional(float vh) const {
        return Albedo * Compensation(DielectricFresnel(vh, 1 / Ior));
    }
    float3 Energy() const { return Color * (Glossy() ? Directional(NdotV) : Albedo); }
    float Weight() const { return dot(abs(Energy()), float3(1.0f / 3)); }
    float Pdf(float3 v, float3 l) const { return Glossy() ? GgxPdf(N, v, l, GgxAlpha(Roughness)) : DiffusePdf(N, l, 0); }
};

struct SurfaceTerms {
    device const SurfaceHeader *Header;
    device const uint *Table;
    device const float *Values, *Hit;
    float3 V, N, T, B;
    SurfaceTerms(const thread PbrClosure &cl) {
        const thread auto &ctx = *cl.Surface;
        const auto p = BindlessBuffer(MaterialPattern, ctx.S.B, ctx.S.View.PatternSlot)[ctx.In.MaterialIndex].Program;
        Header = reinterpret_cast<device const SurfaceHeader *>(BindlessBuffer(uint, ctx.S.B, ctx.S.View.PatternSlot) + p.Images.Offset) - 1;
        Table = reinterpret_cast<device const uint *>(Header) - Header->Words;
        Values = BindlessBuffer(float, ctx.S.B, p.Values.Slot) + p.Values.Offset;
        Hit = EnablePatterns && ctx.PatternWord ? BindlessBuffer(float, ctx.S.B, ctx.S.View.PatternWordSlot) + ctx.PatternWord : nullptr;
        V = cl.V;
        N = cl.Normal.ng;
        T = cl.Normal.t;
        B = cl.Normal.b;
    }
    uint Count() const { return Header->Count; }
    float3 Emission() const { return Header->Emission == InvalidOffset ? float3(0) : Vector(Header->Emission); }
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
        SurfaceTerm t;
        t.Kind = l.Kind;
        float3 n = l.Normal == InvalidOffset ? N : safeNormalize(Vector(l.Normal), N);
        if (!t.Back() && dot(n, V) < 0) n = -n;
        t.N = t.Back() ? -n : n;
        t.NdotV = max(dot(n, V), 1e-6f);
        t.Albedo = 1;
        t.Roughness = 0;
        if (t.Glossy()) {
            const float3 x = l.Tangent == InvalidOffset ? T : Vector(l.Tangent);
            t.T = safeNormalize(x - n * dot(x, n), safeNormalize(cross(B, n), T));
            t.B = cross(n, t.T);
            const auto a = Read(l.Roughness);
            t.Alpha = clamp(float2(a[0], a[1]), 1e-6f, 1.0f);
            const float alpha = sqrt(t.Alpha.x * t.Alpha.y);
            t.Roughness = sqrt(alpha);
            t.Ior = max(1e-6f, *Read(l.Ior));
            const float2 terms = MaterialXGgxTerms(t.NdotV, alpha);
            const float f0 = sq((t.Ior - 1) / (t.Ior + 1));
            t.Albedo = f0 * terms.x + terms.y;
            t.MultipleScatter = 1 / max(terms.x + terms.y, 1e-6f) - 1;
        } else if (l.Roughness != InvalidOffset) {
            t.Roughness = *Read(l.Roughness);
            // MaterialX pbrlib's directional albedo fit for qualitative Oren-Nayar.
            const float2 fit = 1 + (float2(-0.4297f, -0.6076f) - float2(0.7632f, 0.4993f) * t.NdotV) * t.Roughness + float2(1.4385f, 2.0315f) * sq(t.Roughness);
            t.Albedo = fit.x / fit.y;
        }
        return t;
    }
    float Coat(uint i, float vh) const {
        const auto coat = Lobe(i);
        const auto g = Angular(coat);
        return 1 - max(*Read(coat.Weight), 0.f) * g.Directional(vh < 0 ? g.NdotV : vh);
    }
    // Keep composite coat attenuation out of the register footprint of ordinary lobes.
    __attribute__((noinline)) float Filter(uint offset, float vh) const {
        float live[32];
        uint n = 0;
        const uint end = offset + 1 + Table[offset];
        for (uint j = offset + 1; j < end; j += 2) {
            const auto kind = SurfaceFilter(Table[j] & 255);
            const uint arg = Table[j + 1];
            if (kind == SurfaceFilter::Dielectric) live[n++] = Coat(arg, vh);
            else if (kind == SurfaceFilter::Clear || kind == SurfaceFilter::Opaque) live[n++] = float(kind == SurfaceFilter::Clear);
            else {
                const float b = live[--n], a = live[n - 1];
                live[n - 1] = kind == SurfaceFilter::Add ? max(a + b - 1, 0.f) : kind == SurfaceFilter::Layer ? a * b :
                    Table[j] >> 8 ? mix(a, b, *Read(arg)) : mix(b, a, *Read(arg));
            }
        }
        return live[0];
    }
    float3 Weighted(SurfaceLobe l, float3 color, float vh) const {
        const auto factors = reinterpret_cast<device const SurfaceFactor *>(Table + l.Factors);
        for (uint j = 0; j < l.Count; ++j) {
            const auto f = factors[j];
            if (f.Kind == SurfaceFactorKind::Coat) color *= Coat(f.Source, vh);
            else if (f.Kind == SurfaceFactorKind::Filter) color *= Filter(f.Source, vh);
            else if (f.Kind == SurfaceFactorKind::Color) color *= saturate(Vector(f.Source));
            else {
                const float w = *Read(f.Source);
                color *= f.Kind == SurfaceFactorKind::Scalar ? saturate(w) : f.Kind == SurfaceFactorKind::Mix ? w : 1 - w;
            }
        }
        return color;
    }
    SurfaceTerm Get(uint i, float vh = -1, thread float *sample_weight = nullptr) const {
        const auto l = Lobe(i);
        auto t = Angular(l);
        const float3 color = Vector(l.Color);
        const float3 base = (t.Glossy() ? max(color, 0.f) : color) * max(*Read(l.Weight), 0.f);
        // Selection uses view attenuation even when the evaluated response uses the half vector.
        if (sample_weight) {
            t.Color = Weighted(l, base, -1);
            *sample_weight = t.Weight();
        }
        t.Color = Weighted(l, base, vh);
        return t;
    }
};

// Use base and coat GGX albedo terms and volume transmittance through the full thickness.
inline void LayerLobes(thread PbrClosure &cl, float2 terms, float2 coat_terms, float3 dielectric_f0, float3 iridescent_dielectric, float3 iridescent_metal, float3 attenuation) {
    constexpr float CoatF0 = 0.04f; // Dielectric with IOR 1.5
    float base_weight = 1.0f;
    cl.CoatF0 = cl.CoatF90 = cl.CoatAlbedo = 0.0f;
    if (cl.HasClearcoat) {
        const float coat_scale = cl.Clearcoat * GgxCompensation(float3(CoatF0), float3(1), coat_terms).x;
        cl.CoatF0 = coat_scale * CoatF0;
        cl.CoatF90 = coat_scale;
        cl.CoatAlbedo = cl.CoatF0 * coat_terms.x + cl.CoatF90 * coat_terms.y;
        base_weight = 1.0f - cl.CoatAlbedo;
    }
    cl.CoatThroughput = base_weight;
    cl.SheenAlpha = SheenAlpha(cl.SheenRoughness);
    // Limit sheen albedo to one at grazing angles to conserve energy.
    cl.SheenAlbedo = cl.HasSheen ? SheenAlbedo(cl.SheenRoughness, cl.NdotV) : 0.0f;
    cl.SheenWeight = cl.HasSheen ? base_weight * cl.SheenColor / max(cl.SheenAlbedo, 1.0f) : float3(0);
    if (cl.HasSheen) base_weight *= 1.0f - max3(cl.SheenColor.r, cl.SheenColor.g, cl.SheenColor.b) * min(cl.SheenAlbedo, 1.0f);

    const float iridescence = EnableIridescence && cl.Iridescence > 0.0f ? cl.Iridescence : 0.0f;
    const float metal = base_weight * cl.Metallic;
    const PbrBaseLayer layer =
        BaseLayer(terms, metal, base_weight - metal, cl.BaseColor.rgb, dielectric_f0, cl.SpecularWeight, float3(1), iridescence, iridescent_dielectric, iridescent_metal);
    cl.SpecularF0 = layer.SpecularF0;
    cl.SpecularF90 = layer.SpecularF90;
    cl.SpecularAlbedo = layer.SpecularF0 * terms.x + layer.SpecularF90 * terms.y;
    // Specular transmission, diffuse transmission and diffuse reflection share the layer beneath the dielectric reflection.
    const float transmitted = layer.Beneath * cl.Transmission;
    const float diffuse = layer.Beneath - transmitted;
    cl.TransmissionWeight = transmitted * cl.BaseColor.rgb * attenuation;
    cl.DiffuseTransmissionWeight = diffuse * cl.DiffuseTransmission * cl.DiffuseTransmissionColor * attenuation;
    cl.DiffuseWeight = diffuse * (1.0f - cl.DiffuseTransmission) * cl.BaseColor.rgb;
}

// Layer OpenPbr fuzz over coat and then the metal and dielectric mixture at the view direction.
// Use color before base weighting, GGX terms including F82 tint and untinted dielectric Fresnel before specular weighting.
inline void LayerOpenPbr(thread PbrClosure &cl, const thread PbrContext &ctx, device const PBRMaterial &m, float3 color, float3 terms, float2 coat_terms, float dielectric_f0, float dielectric_f90, float3 iridescent_dielectric, float3 iridescent_metal, float3 attenuation) {
    device const OpenPbr &o = m.OpenPbr;
    const float subsurface = ctx.Computes(PbrInput::SubsurfaceWeight) ? saturate(ctx.Computed(PbrInput::SubsurfaceWeight)) : o.SubsurfaceWeight;
    const float3 subsurface_color = ctx.Computes(PbrInput::SubsurfaceColor) ? ctx.Computed3(PbrInput::SubsurfaceColor) : float3(o.SubsurfaceColor);
    float base = 1.0f;
    cl.HasFuzz = EnableFuzz && o.FuzzWeight > 0.0f && any(cl.SheenColor > float3(0.0f));
    cl.FuzzWeight = float3(0);
    cl.FuzzAlbedo = 0.0f;
    cl.Fuzz = {};
    if (cl.HasFuzz) {
        cl.FuzzAlbedo = ZeltnerAlbedo(cl.NdotV, cl.SheenRoughness);
        cl.Fuzz = {eevee_ltc::from_incident_vector(cl.N, cl.V), ZeltnerInverse(cl.NdotV, cl.SheenRoughness)};
        cl.FuzzWeight = o.FuzzWeight * cl.SheenColor;
        base = 1.0f - o.FuzzWeight * cl.FuzzAlbedo;
    }
    float3 substrate(base);
    cl.CoatF0 = cl.CoatF90 = cl.CoatAlbedo = 0.0f;
    if (cl.HasClearcoat) {
        const float coat_ior = max(o.CoatIor, 1e-4f), coat_f0 = eevee_glass::square((coat_ior - 1.0f) / (coat_ior + 1.0f));
        const float scale = base * cl.Clearcoat * GgxCompensation(float3(coat_f0), float3(1), coat_terms).x;
        cl.CoatF0 = scale * coat_f0;
        cl.CoatF90 = scale;
        cl.CoatAlbedo = cl.CoatF0 * coat_terms.x + cl.CoatF90 * coat_terms.y;
        // Light reflected back inside the coat darkens the base by the base's estimated albedo.
        const float k = 1.0f - (1.0f - coat_f0) / (coat_ior * coat_ior);
        const float3 estimate = mix(mix(color, subsurface_color, subsurface), color * cl.SpecularWeight, cl.Metallic);
        const float3 darkening = mix(float3(1), (1.0f - k) / (1.0f - estimate * k), cl.Clearcoat * o.CoatDarkening);
        const float3 coat_color = ctx.Computes(PbrInput::CoatColor) ? ctx.Computed3(PbrInput::CoatColor) : float3(o.CoatColor);
        substrate = (base - cl.CoatAlbedo) * mix(float3(1), coat_color, cl.Clearcoat) * darkening;
        const float grazing = 1.0f - cl.ClearcoatNdotV, grazing5 = grazing * grazing * grazing * grazing * grazing;
        cl.EmissionTint = mix(float3(1), coat_color * (1.0f - coat_f0) * (1.0f - grazing5), cl.Clearcoat);
    }
    cl.CoatThroughput = 1.0f;

    cl.BaseColor.rgb = color * o.BaseWeight;
    const float3 base_color = cl.BaseColor.rgb;
    const float iridescence = EnableIridescence && cl.Iridescence > 0.0f ? cl.Iridescence : 0.0f;
    const PbrBaseLayer layer = BaseLayer(terms.xy, cl.Metallic * cl.SpecularWeight, 1.0f - cl.Metallic, base_color, float3(dielectric_f0), dielectric_f90, cl.SpecularColor, iridescence, iridescent_dielectric, iridescent_metal);
    cl.SpecularF82 = EnableMetalTint ? substrate * layer.MetalF90 * F82Coefficient(base_color, float3(1), cl.SpecularColor * cl.SpecularWeight) : float3(0);
    cl.SpecularF0 = substrate * layer.SpecularF0;
    cl.SpecularF90 = substrate * layer.SpecularF90;
    cl.SpecularAlbedo = cl.SpecularF0 * terms.x + cl.SpecularF90 * terms.y - cl.SpecularF82 * terms.z;

    // Specular transmission and the opaque base of diffuse and subsurface light share the layer beneath the dielectric reflection.
    const float3 beneath = substrate * layer.Beneath;
    const float3 transmitted = beneath * cl.Transmission, opaque = beneath - transmitted;
    // Use transmission color as a surface tint without depth or as the volume attenuation color at the given depth.
    cl.TransmissionWeight = transmitted * (m.Volume.AttenuationDistance > 0.0f ? float3(1) : float3(m.Volume.AttenuationColor)) * attenuation;
    // Split thin-wall subsurface diffuse light between reflection and transmission by anisotropy.
    const float g = o.SubsurfaceAnisotropy;
    const bool split = EnableDiffuseTrans && subsurface > 0.0f && m.Volume.ThicknessFactor == 0.0f;
    const float3 diffuse_color = split ? (1.0f - subsurface) * base_color + subsurface * subsurface_color * (0.5f - 0.5f * g) : mix(base_color, subsurface_color, subsurface);
    if (EnableDiffuseRoughness && o.DiffuseRoughness > 0.0f) cl.Eon = PrepareEon(diffuse_color, saturate(o.DiffuseRoughness), cl.NdotV);
    cl.DiffuseWeight = opaque * (cl.Eon.Roughness > 0.0f ? cl.Eon.Albedo : diffuse_color);
    cl.DiffuseTransmission = split ? subsurface : 0.0f;
    cl.DiffuseTransmissionColor = subsurface_color;
    cl.DiffuseTransmissionWeight = split ? opaque * subsurface * subsurface_color * (0.5f + 0.5f * g) : float3(0);
}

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

    if (topology != uint(MeshPrimitiveTopology::Triangle) && in.Color.a > 0.0f && view.DebugChannel == DebugChannel::None) {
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
    if (material.AlphaMode == MaterialAlphaMode::Opaque) base_color.a = 1.0f;

    const bool no_normal = topology != uint(MeshPrimitiveTopology::Triangle) && dot(world_normal, world_normal) < 1e-12f;
    if (no_normal || (material.Unlit != 0u && view.DebugChannel == DebugChannel::None)) {
        if (material.AlphaMode == MaterialAlphaMode::Mask) {
            if constexpr (Culls)
                if (!ctx.Secondary && base_color.a < material.AlphaCutoff) {
                    if constexpr (Fragment) discard_fragment();
                    else return true;
                }
            base_color.a = 1.0f;
        }
        float3 color = base_color.rgb;
        if (no_normal) {
            float3 emissive = float3(material.EmissiveFactor) * material.EmissiveStrength;
            if (material.EmissiveTexture.Slot != InvalidSlot) emissive *= ctx.SampleTexture(material.EmissiveTexture).rgb;
            color += emissive;
        }
        unlit = TransmissionPrepass || ctx.Secondary ? float4(color, base_color.a) : float4(color * view.Exposure, base_color.a);
        return true;
    }
    return false;
}

// Use raster gradients for fragment evaluation.
template<bool Fragment>
__attribute__((always_inline)) inline PbrClosure EvaluatePbrMaterial(const thread Scene &scene, constant SceneViewUBO &view, const thread PbrContext &ctx, float4 base_color, texture2d_array<float> lut) {
    const thread MeshVaryings &in = ctx.In;
    device const PBRMaterial &material = scene.Materials(view.MaterialSlot)[in.MaterialIndex];
    PbrClosure cl{};
    cl.Material = &material;
    cl.BaseColor = base_color;

    const float3 v = ctx.ViewDirection();
    const NormalInfo normal_info = ctx.GetNormalInfo<Fragment>(material);
    const float3 n = normal_info.n;
    cl.V = v;
    cl.Normal = normal_info;
    cl.N = n;
    cl.NdotV = clampedDot(n, v);

    if (ctx.Distribution()) {
        cl.Surface = &ctx;
        cl.BaseColor.rgb = 0;
        cl.Roughness = 1;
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
    cl.Metallic = mr.x;
    cl.Roughness = mr.y;
    const bool open_pbr = EnableOpenPbr && material.Model == SurfaceModel::OpenPbr;
    cl.OpenPbr = open_pbr;
    cl.EmissionTint = float3(1);

    if (EnableSheen || EnableFuzz) {
        cl.SheenColor = float3(material.Sheen.ColorFactor);
        if (ctx.Samples(material.Sheen.ColorTexture, PbrInput::SheenColor)) cl.SheenColor *= ctx.SampleTexture(material.Sheen.ColorTexture).rgb;
        cl.SheenRoughness = clamp(material.Sheen.RoughnessFactor, 0.0f, 1.0f);
        if (ctx.Samples(material.Sheen.RoughnessTexture, PbrInput::SheenRoughness)) cl.SheenRoughness *= ctx.SampleChannel(material.Sheen.RoughnessTexture, ColorChannel::Alpha);
        if (ctx.Computes(PbrInput::SheenColor)) cl.SheenColor = ctx.Computed3(PbrInput::SheenColor);
        if (ctx.Computes(PbrInput::SheenRoughness)) cl.SheenRoughness = clamp(ctx.Computed(PbrInput::SheenRoughness), 0.0f, 1.0f);
    }
    cl.HasSheen = EnableSheen && !open_pbr && any(cl.SheenColor > float3(0.0f));

    const float4 specular = ctx.SpecularColorStrength(material);
    cl.Ior = ctx.Ior(material);
    const float f0_ior_t = (cl.Ior - 1.0f) / (cl.Ior + 1.0f);
    const float f0_ior = f0_ior_t * f0_ior_t;
    const float3 f0_dielectric = min(float3(f0_ior) * specular.rgb, float3(1.0f));
    cl.SpecularWeight = specular.a;
    cl.SpecularColor = specular.rgb;

    cl.Transmission = EnableTransmission && !ctx.Opaque ? ctx.Transmission(material) : 0.0f;
    // The transmission prepass drops transmissive fragments so it captures the opaque geometry behind them.
    if constexpr (Fragment)
        if (TransmissionPrepass && cl.Transmission > 0.0f) discard_fragment();
    if (EnableDiffuseTrans) {
        cl.DiffuseTransmission = material.DiffuseTransmission.Factor;
        if (material.DiffuseTransmission.Texture.Texture.Slot != InvalidSlot) cl.DiffuseTransmission *= ctx.SampleChannel(material.DiffuseTransmission.Texture, ColorChannel::Alpha);
        cl.DiffuseTransmissionColor = float3(material.DiffuseTransmission.ColorFactor);
        if (material.DiffuseTransmission.ColorTexture.Slot != InvalidSlot) cl.DiffuseTransmissionColor *= ctx.SampleTexture(material.DiffuseTransmission.ColorTexture).rgb;
    }
    // KHR_materials_volume thickness converts from model to world space for Beer's law.
    cl.Thickness = ctx.Thickness(material);
    cl.TransmissionRay = cl.Transmission > 0.0f ? normalize(refract(-v, n, 1.0f / cl.Ior)) * cl.Thickness : float3(0);

    cl.ClearcoatN = normal_info.ng;
    if (EnableClearcoat) {
        cl.Clearcoat = material.Clearcoat.Factor;
        if (ctx.Samples(material.Clearcoat.Texture, PbrInput::Clearcoat)) cl.Clearcoat *= ctx.SampleChannel(material.Clearcoat.Texture, ColorChannel::Red);
        cl.ClearcoatRoughness = clamp(material.Clearcoat.RoughnessFactor, 0.0f, 1.0f);
        if (ctx.Samples(material.Clearcoat.RoughnessTexture, PbrInput::ClearcoatRoughness)) cl.ClearcoatRoughness *= ctx.SampleChannel(material.Clearcoat.RoughnessTexture, ColorChannel::Green);
        if (ctx.Computes(PbrInput::Clearcoat)) cl.Clearcoat = ctx.Computed(PbrInput::Clearcoat);
        if (ctx.Computes(PbrInput::ClearcoatRoughness)) cl.ClearcoatRoughness = ctx.Computed(PbrInput::ClearcoatRoughness);
        cl.ClearcoatRoughness = clamp(cl.ClearcoatRoughness, 0.0f, 1.0f);
        if (ctx.Computes(PbrInput::ClearcoatNormal)) {
            cl.ClearcoatN = normalize(GetNormalMapTBN(normal_info.t, normal_info.b, normal_info.ng, material.Clearcoat.NormalTexture.UvRotation) * normalize(ctx.Computed3(PbrInput::ClearcoatNormal)));
        } else if (material.Clearcoat.NormalTexture.Slot != InvalidSlot) {
            float3 cc_ntex = ctx.SampleTexture(material.Clearcoat.NormalTexture).rgb * 2.0f - float3(1.0f);
            cc_ntex *= float3(float2(material.Clearcoat.NormalScale), 1.0f);
            cl.ClearcoatN = normalize(GetNormalMapTBN(normal_info.t, normal_info.b, normal_info.ng, material.Clearcoat.NormalTexture.UvRotation) * normalize(cc_ntex));
        }
        cl.ClearcoatNdotV = clampedDot(cl.ClearcoatN, v);
    }
    cl.HasClearcoat = EnableClearcoat && cl.Clearcoat > 0.0f;
    if (open_pbr && cl.HasClearcoat) {
        // The coat roughens the specular lobe beneath it.
        const float r2 = cl.Roughness * cl.Roughness, c2 = cl.ClearcoatRoughness * cl.ClearcoatRoughness;
        cl.Roughness = mix(cl.Roughness, sqrt(sqrt(min(1.0f, 2.0f * c2 * c2 + r2 * r2))), cl.Clearcoat);
    }

    cl.AnisotropyDirection = float2(1.0f, 0.0f);
    if (EnableAnisotropy) {
        cl.AnisotropyStrength = material.Anisotropy.Strength;
        cl.AnisotropyDirection = float2(cos(material.Anisotropy.Rotation), sin(material.Anisotropy.Rotation));
        if (ctx.Samples(material.Anisotropy.Texture, PbrInput::AnisotropyRotation) || ctx.Samples(material.Anisotropy.Texture, PbrInput::AnisotropyStrength)) {
            const float3 anisotropySample = ctx.SampleTexture(material.Anisotropy.Texture).rgb;
            const float2 texDir = anisotropySample.xy * 2.0f - float2(1.0f);
            const float2 dir = cl.AnisotropyDirection;
            cl.AnisotropyDirection = normalize(float2x2(float2(dir.x, dir.y), float2(-dir.y, dir.x)) * texDir);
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
        cl.AnisotropicB = cross(normal_info.ng, cl.AnisotropicT);
    }
    cl.HasAnisotropy = EnableAnisotropy && cl.AnisotropyStrength > 0.0f;
    cl.AnisotropicAlpha = open_pbr ? OpenPbrAnisotropicAlpha(GgxAlpha(cl.Roughness), cl.AnisotropyStrength) : float2(0);

    // Scale reflectance by OpenPBR specular weight using the specular IOR relative to the coat.
    float open_f0 = 0.0f, open_f90 = 0.0f;
    if (open_pbr) {
        const float ratio = cl.Ior / max(material.OpenPbr.CoatIor, 1e-4f);
        const float eta = mix(cl.Ior, ratio > 1.0f ? ratio : 1.0f / ratio, cl.Clearcoat);
        const float r = (eta - 1.0f) / (eta + 1.0f);
        open_f0 = clamp(cl.SpecularWeight * r * r, 0.0f, 0.99999f);
        open_f90 = open_f0 > 0.0f ? 1.0f : 0.0f;
    }
    const float3 iridescent_f0 = open_pbr ? float3(open_f0) : f0_dielectric;

    float3 iridescence_fresnel_dielectric = float3(0.0f);
    float3 iridescence_fresnel_metallic = float3(0.0f);
    if (EnableIridescence) {
        const float2 film = ctx.ThinFilm(material);
        cl.Iridescence = film.x;
        cl.IridescenceThickness = film.y;
        // Iridescence Fresnel evaluates once at NdotV to match the reference implementation.
        iridescence_fresnel_dielectric = evalIridescence(1.0f, material.Iridescence.Ior, cl.NdotV, cl.IridescenceThickness, iridescent_f0);
        iridescence_fresnel_metallic = evalIridescence(1.0f, material.Iridescence.Ior, cl.NdotV, cl.IridescenceThickness, base_color.rgb);
    }
    const float2 coat_terms = cl.HasClearcoat ? GgxAlbedoTerms(lut, cl.ClearcoatRoughness, cl.ClearcoatNdotV).xy : float2(0);
    const float3 attenuation = cl.Transmission > 0.0f || cl.DiffuseTransmission > 0.0f ? applyVolumeAttenuation(float3(1), cl.Thickness, float3(material.Volume.AttenuationColor), material.Volume.AttenuationDistance) : float3(1);
    const float3 terms = GgxAlbedoTerms(lut, cl.Roughness, cl.NdotV);
    if (open_pbr) LayerOpenPbr(cl, ctx, material, base_color.rgb, terms, coat_terms, open_f0, open_f90, iridescence_fresnel_dielectric, iridescence_fresnel_metallic, attenuation);
    else LayerLobes(cl, terms.xy, coat_terms, f0_dielectric * cl.SpecularWeight, iridescence_fresnel_dielectric, iridescence_fresnel_metallic, attenuation);
    return cl;
}
