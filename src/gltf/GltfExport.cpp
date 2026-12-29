#include "GltfConvert.h"
#include "GltfScene.h"
#include "MaterialTable.h"
#include "TransformExport.h"
#include "project/Assets.h"
#include "render/LightComponents.h"
#include "render/SurfaceFields.h"
#include "scene/Instance.h"
#include "timeline/Timeline.h"

#include "Camera.h"
#include "Parallel.h"
#include "Profile.h"
#include "TransformMath.h"
#include "Variant.h"
#include "animation/Clips.h"
#include "animation/Fields.h"
#include "animation/MorphWeights.h"
#include "animation/Refine.h"
#include "armature/Armature.h"
#include "armature/ArmatureComponents.h"
#include "audio/AudioSystem.h"
#include "audio/ContactModel.h"
#include "audio/ContactSurface.h"
#include "audio/ModalModes.h"
#include "gltf/AnimationPointers.h"
#include "graph/Graph.h"
#include "graph/MaterialGraphs.h"
#include "image/ImageEncode.h"
#include "mesh/MeshComponents.h"
#include "mesh/MeshPipelines.h"
#include "mesh/MeshStore.h"
#include "mesh/Neighborhood.h"
#include "numeric/FastGltf.h"
#include "render/GpuBufferOps.h"
#include "render/GpuBuffers.h"
#include "render/MaterialComponents.h"
#include "render/ObjectGeometry.h"
#include "render/SceneUpdates.h"
#include "scene/SceneGraph.h"

#include <fastgltf/base64.hpp>
#include <fastgltf/core.hpp>
#include <simdjson.h>

namespace gltf {
using namespace detail;
namespace {
struct ExportExtras {
    const ExtrasMap &Source;
    std::span<const std::optional<uint32_t>> SceneSources, TextureSources, NodeSources;
    std::span<const std::string *const> ImageExtras;
    std::span<const std::vector<std::string>> TargetNames; // By mesh
};

// A source without names stays without them while every name is the default.
std::optional<std::string> MeshExtras(const std::optional<std::string> &source, std::span<const std::string> names) {
    simdjson::dom::parser parser;
    simdjson::dom::object fields;
    const bool parsed = source && parser.parse(*source).get(fields) == simdjson::SUCCESS;
    const bool named = (parsed && fields["targetNames"].error() == simdjson::SUCCESS) ||
        !std::ranges::all_of(std::views::iota(size_t{0}, names.size()), [&](size_t i) { return names[i] == DefaultTargetName(uint32_t(i)); });
    if (!named) return source;
    simdjson::builder::string_builder out;
    out.start_object();
    if (parsed)
        for (const auto [key, value] : fields) {
            if (key == "targetNames") continue;
            out.escape_and_append_with_quotes(key);
            out.append_colon();
            out.append_raw(simdjson::minify(value));
            out.append_comma();
        }
    out.append_key_value("targetNames", names);
    out.end_object();
    return std::string{std::string_view{out}};
}

std::optional<std::string> EmitExtras(size_t idx, fastgltf::Category cat, void *userPtr) {
    if (!userPtr) return std::nullopt;
    const auto &extras = *static_cast<const ExportExtras *>(userPtr);
    if (cat == fastgltf::Category::Images) {
        if (idx >= extras.ImageExtras.size() || !extras.ImageExtras[idx] || extras.ImageExtras[idx]->empty()) return std::nullopt;
        return *extras.ImageExtras[idx];
    }
    if (cat == fastgltf::Category::Scenes || cat == fastgltf::Category::Textures || cat == fastgltf::Category::Nodes) {
        const auto sources = cat == fastgltf::Category::Scenes ? extras.SceneSources : cat == fastgltf::Category::Textures ? extras.TextureSources :
                                                                                                                             extras.NodeSources;
        if (idx >= sources.size() || !sources[idx]) return std::nullopt;
        idx = *sources[idx];
    }
    const auto it = extras.Source.find(ExtrasKey(uint32_t(cat), idx));
    const auto source = it != extras.Source.end() ? std::optional{it->second} : std::nullopt;
    return cat == fastgltf::Category::Meshes && idx < extras.TargetNames.size() ? MeshExtras(source, extras.TargetNames[idx]) : source;
}

template<typename T, typename U>
fastgltf::optional<T> ToFgOpt(const std::optional<U> &o) { return o ? fastgltf::optional<T>{T(*o)} : fastgltf::optional<T>{}; }
template<typename T, typename U, typename Fn>
fastgltf::optional<T> ToFgOpt(const std::optional<U> &o, Fn &&fn) { return o ? fastgltf::optional<T>{fn(*o)} : fastgltf::optional<T>{}; }

fastgltf::optional<fastgltf::AccessorBoundsArray> MakeBounds(std::initializer_list<double> vals) {
    auto arr = fastgltf::AccessorBoundsArray::ForType<double>(vals.size());
    size_t i = 0;
    for (const double v : vals) arr.set<double>(i++, v);
    return arr;
}

fastgltf::boxed_optional<fastgltf::TextureTransform> MakeTextureTransform(const ::TextureInfo &ti, const TextureTransformMeta *meta, bool &used) {
    const bool has_transform = ti.UvOffset.x != 0.f || ti.UvOffset.y != 0.f ||
        ti.UvScale.x != 1.f || ti.UvScale.y != 1.f ||
        ti.UvRotation != 0.f;
    const bool source_had_ext = meta && meta->SourceHadExtension;
    if (!has_transform && !source_had_ext) return {};
    used = true;
    return fastgltf::boxed_optional<fastgltf::TextureTransform>{fastgltf::TextureTransform{
        .rotation = ti.UvRotation,
        .uvOffset = std::bit_cast<fastgltf::math::nvec2>(ti.UvOffset),
        .uvScale = std::bit_cast<fastgltf::math::nvec2>(ti.UvScale),
        .texCoordIndex = meta && meta->SourceTexCoordOverride ? fastgltf::optional<size_t>{*meta->SourceTexCoordOverride} : fastgltf::optional<size_t>{},
    }};
}

fastgltf::TextureInfo ToFgTextureInfo(const ::TextureInfo &ti, const TextureTransformMeta *meta, bool &transform_used) {
    // Keep a source's base index and override only while they still give the texture's set.
    const bool held = meta && meta->SourceTexCoordOverride.value_or(meta->SourceBaseTexCoord) == ti.TexCoord;
    auto transform = MakeTextureTransform(ti, meta, transform_used);
    if (transform && !held) transform->texCoordIndex.reset();
    return {.textureIndex = ti.Slot, .texCoordIndex = held ? meta->SourceBaseTexCoord : ti.TexCoord, .transform = std::move(transform)};
}
fastgltf::optional<fastgltf::TextureInfo> ToFgTexInfo(const ::TextureInfo &ti, const TextureTransformMeta *meta, bool &transform_used) {
    if (ti.Slot == InvalidSlot) return {};
    return ToFgTextureInfo(ti, meta, transform_used);
}
template<typename Info> fastgltf::optional<Info> ToFgScaledTexInfo(const ::TextureInfo &ti, float factor, const TextureTransformMeta *meta, bool &transform_used) {
    if (ti.Slot == InvalidSlot) return {};
    return Info{ToFgTextureInfo(ti, meta, transform_used), factor};
}

template<typename O, typename T, typename OF, typename TF>
void WriteField(T &theirs, const O &ours, const MaterialField<O, T, OF, TF> &field, bool &transform_used) {
    if constexpr (std::same_as<OF, ::TextureInfo>) theirs.*field.Theirs = ToFgTexInfo(ours.*field.Ours, nullptr, transform_used);
    else if constexpr (std::same_as<OF, TextureChannel>) theirs.*field.Theirs = ToFgTexInfo((ours.*field.Ours).Texture, nullptr, transform_used);
    else theirs.*field.Theirs = std::bit_cast<TF>(ours.*field.Ours);
}
template<typename O, typename T>
void WriteField(T &theirs, const O &ours, const MaterialNormalField<O, T> &field, bool &transform_used) {
    theirs.*field.Theirs = ToFgScaledTexInfo<fastgltf::NormalTextureInfo>(ours.*field.Texture, (ours.*field.Scale).x, nullptr, transform_used);
}
template<typename O, typename T>
void WriteField(T &theirs, const O &ours, const MaterialDistanceField<O, T> &field, bool &) {
    const auto distance = ours.*field.Ours;
    theirs.*field.Theirs = distance > 0.f ? distance : std::numeric_limits<fastgltf::num>::infinity();
}

fastgltf::Camera ConvertCameraToFg(const CameraOptics &optics, std::string_view name) {
    const auto lens = ViewLens(optics);
    fastgltf::Camera camera{.name = std::string{name}};
    if (const auto *p = std::get_if<Perspective>(&lens)) {
        fastgltf::Camera::Perspective projection{.yfov = p->FieldOfViewRad, .znear = p->NearClip};
        if (p->HasAspectRatio()) projection.aspectRatio = p->AspectRatio;
        if (p->HasFarClip()) projection.zfar = p->FarClip;
        camera.camera = projection;
    } else {
        const auto &o = std::get<Orthographic>(lens);
        camera.camera = fastgltf::Camera::Orthographic{.xmag = o.Mag.x, .ymag = o.Mag.y, .zfar = o.FarClip, .znear = o.NearClip};
    }
    return camera;
}

// Only the active animation changes a field from its rest.
template<class T> T RestOf(const state::Registry &r, state::Entity e, T record) {
    for (const auto &channel : ChannelsOf(animation::ActiveClip(r, e))) animation::ApplyChannel(record, channel);
    return record;
}
template<class T> T RestOf(const state::Registry &r, state::Entity e) { return RestOf(r, e, r.get<const T>(e)); }

std::vector<float> LayerWeights(const MeshStore::Record &record, std::span<const float> values) {
    std::vector<float> result(record.MorphTargetCount);
    ResolveShapes(record.Shapes, values, [&](auto l, float w) { result[l] = w; });
    return result;
}

std::vector<float> RestWeights(const state::Registry &r, state::Entity e) {
    auto weights = RecordOf(r, r.get<const ObjectGeometry>(e).Entity).DefaultMorphWeights;
    animation::ReadRest(r, e, animation::WeightsTarget(r, e), weights);
    return weights;
}

// A channel for one weight needs KHR_animation_pointer, which many viewers do not read.
void PackWeights(const state::Registry &r, state::Entity e, AnimationClip &clip) {
    std::vector<const AnimationChannel *> parts;
    for (const auto &ch : clip.Channels)
        if (ch.Target.Component == state::Key<MorphWeightRange>()) parts.push_back(&ch);
    if (parts.empty()) return;
    const auto rest = RestWeights(r, e);
    const auto &first = *parts.front();
    if (first.Target.Count == rest.size() || first.Times.empty()) return;
    for (const auto *ch : parts)
        if (ch->Curve() || !ch->Blocks.empty() || ch->Interp != first.Interp || ch->Times != first.Times || ch->Target.Offset / sizeof(float) + ch->Target.Count > rest.size()) return;
    AnimationChannel packed{.Target = animation::WeightsTarget(r, e), .Interp = first.Interp, .Times = first.Times};
    const bool cubic = packed.Interp == AnimationInterpolation::CubicSpline;
    auto &values = packed.Values();
    for (size_t row = 0; row < packed.Times.size() * (cubic ? 3 : 1); ++row) {
        const auto start = values.size();
        // A cubic key is its incoming tangents, values and outgoing tangents.
        if (cubic && row % 3 != 1) values.resize(start + rest.size());
        else values.append_range(rest);
        for (const auto *ch : parts) std::copy_n(ch->Values().begin() + row * ch->Target.Count, ch->Target.Count, values.begin() + start + ch->Target.Offset / sizeof(float));
    }
    std::erase_if(clip.Channels, [](const auto &ch) { return ch.Target.Component == state::Key<MorphWeightRange>(); });
    clip.Channels.push_back(std::move(packed));
}

// A logical cubic is cubic on each side of a knot. Split at every crossing, including return crossings after overshoot.
AnimationChannel LayerTrack(std::span<const BlendShape> shapes, uint32_t count, const AnimationChannel &source) {
    const auto width = source.Target.Count;
    const bool cubic = source.Interp == AnimationInterpolation::CubicSpline;
    AnimationChannel out{.Target = {source.Target.Component, 0, uint16_t(count)}, .Interp = source.Interp, .Times = source.Times};
    for (size_t k = 1; source.Interp != AnimationInterpolation::Step && k < source.Times.size(); ++k) {
        const double start = source.Times[k - 1], dt = source.Times[k] - start;
        if (dt <= 0) continue;
        for (uint32_t j = 0; j < width; ++j) {
            const auto &shape = shapes[j];
            if (shape.Inbetweens.empty()) continue;
            const auto i0 = source.ValueOffset(k - 1) + j, i1 = source.ValueOffset(k) + j;
            const double p = source.Values()[i0], diff = source.Values()[i1] - p;
            const double v = cubic ? source.Values()[i0 + width] * dt : diff, u = cubic ? source.Values()[i1 - width] * dt : diff;
            const double a = cubic ? v + u - 2 * diff : 0, b = cubic ? 3 * diff - 2 * v - u : 0;
            const auto eval = [&](double t) { return ((a * t + b) * t + v) * t + p; };
            std::array<double, 4> cuts{0, 1};
            size_t n = 2;
            const auto cut = [&](double t) {
                if (t > 0 && t < 1) cuts[n++] = t;
            };
            if (a != 0 && b * b >= 3 * a * v) {
                const auto d = std::sqrt(b * b - 3 * a * v);
                cut((-b - d) / (3 * a));
                cut((-b + d) / (3 * a));
            } else if (a == 0 && b != 0) cut(-v / (2 * b));
            std::sort(cuts.begin(), cuts.begin() + n);
            const auto split = [&](double w) {
                for (size_t i = 1; i < n; ++i) {
                    double l = cuts[i - 1], h = cuts[i], lo = eval(l), hi = eval(h);
                    if (w < std::min(lo, hi) || w > std::max(lo, hi) || lo == hi) continue;
                    if (!cubic) l = (w - p) / diff;
                    else
                        for (int step = 0; step < 45; ++step) {
                            const auto mid = (l + h) * .5;
                            if ((eval(mid) < w) == (lo < hi)) l = mid;
                            else h = mid;
                        }
                    const float time = float(start + l * dt);
                    if (time > float(start) && time < float(start + dt)) out.Times.push_back(time);
                }
            };
            if (shape.Inbetweens.front().Weight < 0) split(0);
            if (shape.Inbetweens.back().Weight > 1) split(1);
            for (const auto &layer : shape.Inbetweens) split(layer.Weight);
        }
    }
    SortUnique(out.Times);
    out.Values().resize(out.Times.size() * (cubic ? 3 : 1) * count);
    std::vector<float> values(width);
    const auto sample = [&](double seconds, std::span<float> weights) {
        animation::EvaluateChannel(source, seconds, values);
        std::ranges::fill(weights, 0.f);
        ResolveShapes(shapes, values, [&](auto l, float w) { weights[l] = w; });
    };
    for (size_t k = 0; k < out.Times.size(); ++k) sample(out.Times[k], std::span{out.Values()}.subspan(out.ValueOffset(k), count));
    if (cubic) {
        // Recover independent endpoint derivatives from the two interior samples of each cubic segment.
        std::vector<float> x(count), y(count);
        for (size_t k = 1; k < out.Times.size(); ++k) {
            const double t = out.Times[k - 1], dt = out.Times[k] - t;
            sample(t + dt / 3, x);
            sample(t + 2 * dt / 3, y);
            for (size_t i = 0; i < count; ++i) {
                const auto a = out.ValueOffset(k - 1) + i, b = out.ValueOffset(k) + i;
                const double p = out.Values()[a], q = out.Values()[b];
                out.Values()[a + count] = float((-11 * p + 18 * x[i] - 9 * y[i] + 2 * q) / (2 * dt));
                out.Values()[b - count] = float((11 * q - 18 * y[i] + 9 * x[i] - 2 * p) / (2 * dt));
            }
        }
    }
    return out;
}

// Use far-field candela for a bulb and on-axis illuminance for a sun.
float PunctualIntensity(const SceneLight &l) {
    constexpr float pi = std::numbers::pi_v<float>;
    float k = std::max(0.f, l.Gain());
    if (l.Type == LightType::Directional && l.AngularDiameter > 0) {
        const float a = std::clamp(l.AngularDiameter, 0.f, 360.f) * pi / 360;
        const float sin2 = std::sin(a) * std::sin(a);
        if (a > pi / 2) return k * (l.Normalize ? 1 / (2 - sin2) : pi);
        if (!l.Normalize) k *= pi * sin2;
    } else if (l.Type != LightType::Directional && !l.Ideal && l.Radius > 0)
        k *= l.Normalize ? .25f : pi * l.Radius * l.Radius;
    return k;
}
float SpotAngle(const SceneLight &l) { return std::clamp(l.OuterConeAngle, 1.e-6f, std::numbers::pi_v<float> / 2); }
float SpotInner(const SceneLight &l) { return std::clamp(l.InnerAngle(), 0.f, std::nextafter(SpotAngle(l), 0.f)); }

// KHR_lights_punctual bounds RGB to [0,1]. Use one scale per light across clips so
// linear color ramps stay linear and a color edit doesn't require intensity keys.
float LightColorScale(const state::Registry &r, state::Entity entity, SceneLight peak) {
    bool varies = false;
    if (const auto *clips = r.try_get<const AnimationClips>(entity)) {
        for (const auto &clip : clips->Clips) {
            varies |= clip.Find(animation::Target<&SceneLight::UseTemperature>()) || (peak.UseTemperature && clip.Find(animation::Target<&SceneLight::Temperature>()));
            if (const auto *rgb = clip.Find(animation::Target<&SceneLight::Color>())) {
                for (size_t i = 0; i < rgb->Times.size(); ++i) {
                    const auto *v = rgb->Values().data() + rgb->ValueOffset(i);
                    peak.Color = Max(peak.Color, vec3{v[0], v[1], v[2]});
                }
            }
        }
    }
    // The largest component of the blackbody table is red at 1000 K.
    if (varies) {
        peak.Color = vec3{std::max({peak.Color.x, peak.Color.y, peak.Color.z})};
        peak.UseTemperature = 1;
        peak.Temperature = 1000;
    }
    const auto color = peak.Tint();
    return std::max({1.f, color.x, color.y, color.z});
}

fastgltf::Light ConvertLightToFg(const SceneLight &pl, float scale, std::string_view name) {
    const auto type = pl.Type == LightType::Point ? fastgltf::LightType::Point : pl.Type == LightType::Spot ? fastgltf::LightType::Spot :
                                                                                                              fastgltf::LightType::Directional;
    const bool is_spot = type == fastgltf::LightType::Spot;
    return {
        .type = type,
        .color = std::bit_cast<fastgltf::math::nvec3>(Clamp(pl.Tint() / scale, 0.f, 1.f)),
        .intensity = PunctualIntensity(pl) * scale,
        .range = (type != fastgltf::LightType::Directional && pl.Range > 0) ? fastgltf::optional<fastgltf::num>{pl.Range} : fastgltf::optional<fastgltf::num>{},
        .innerConeAngle = is_spot ? fastgltf::optional<fastgltf::num>{SpotInner(pl)} : fastgltf::optional<fastgltf::num>{},
        .outerConeAngle = is_spot ? fastgltf::optional<fastgltf::num>{SpotAngle(pl)} : fastgltf::optional<fastgltf::num>{},
        .name = std::string{name},
    };
}

std::vector<uint32_t> ExportedAttributes(const MeshStore &meshes, uint32_t id, bool corners) {
    std::vector<uint32_t> attributes;
    meshes.ForEachNamedAttribute(id, [&](uint32_t attribute, const NamedAttribute &entry) {
        if (entry.NameView().starts_with('_') && (entry.Domain == AttributeDomain::Vertex || (corners && entry.Domain == AttributeDomain::Corner))) attributes.push_back(attribute);
    });
    return attributes;
}
bool ExportsAsTexcoord(const NamedAttribute &entry) { return IsTexcoord(entry) && !entry.NameView().starts_with('_'); }
// Number the texture coordinates of the exported meshes as TEXCOORD sets.
// An indexed name keeps its index and any other name takes the lowest number unused on the meshes that hold it.
std::map<std::string, uint32_t, std::less<>> TexcoordNumbers(const MeshStore &meshes, std::span<const uint32_t> ids) {
    std::map<std::string, std::vector<uint32_t>> holders;
    for (const auto id : ids) {
        meshes.ForEachNamedAttribute(id, [&](uint32_t, const NamedAttribute &entry) {
            if (ExportsAsTexcoord(entry)) holders[std::string{entry.NameView()}].push_back(id);
        });
    }
    std::map<std::string, uint32_t, std::less<>> numbers;
    std::set<std::pair<uint32_t, uint32_t>> used;
    const auto assign = [&](const std::string &name, std::span<const uint32_t> held, uint32_t number) {
        numbers.emplace(name, number);
        for (const auto id : held) used.emplace(id, number);
    };
    for (const auto &[name, held] : holders) {
        if (const auto index = UvSetIndex(name)) assign(name, held, *index);
    }
    for (const auto &[name, held] : holders) {
        if (numbers.contains(name)) continue;
        uint32_t number = 0;
        while (std::ranges::any_of(held, [&](uint32_t id) { return used.contains({id, number}); })) ++number;
        assign(name, held, number);
    }
    return numbers;
}
std::array<float, 4> AttributeFloats(const MeshStore &meshes, uint32_t attribute, uint32_t handle) {
    return WithAttributeScalar(meshes.GetAttribute(attribute).Type, [&]<AttributeScalar T>() {
        const T value = meshes.AttributeView<T>(attribute)[handle];
        std::array<float, 4> floats{};
        if constexpr (std::integral<T>) floats[0] = float(value);
        else std::memcpy(floats.data(), &value, sizeof(T));
        return floats;
    });
}

enum class BakedMap { Unit,
                      Uniform,
                      Bounded,
                      Range,
                      Normal,
                      Direction };
struct BakedTarget {
    uint32_t Slot, Channel;
    BakedMap Map;
    uint16_t Extension;
};
BakedTarget BakedTargetOf(PbrInput input) {
    using Meta = MaterialSourceMeta;
    switch (input) {
        case PbrInput::BaseColor: return {MTS_BaseColor, 0u, BakedMap::Unit, 0u};
        case PbrInput::Metallic: return {MTS_MetallicRoughness, 2u, BakedMap::Unit, 0u};
        case PbrInput::Roughness: return {MTS_MetallicRoughness, 1u, BakedMap::Unit, 0u};
        case PbrInput::Normal: return {MTS_Normal, 0u, BakedMap::Normal, 0u};
        case PbrInput::Occlusion: return {MTS_Occlusion, 0u, BakedMap::Unit, 0u};
        case PbrInput::Specular: return {MTS_Specular, 3u, BakedMap::Unit, Meta::ExtSpecular};
        case PbrInput::SpecularColor: return {MTS_SpecularColor, 0u, BakedMap::Bounded, Meta::ExtSpecular};
        case PbrInput::Alpha: return {MTS_BaseColor, 3u, BakedMap::Unit, 0u};
        case PbrInput::Iridescence: return {MTS_Iridescence, 0u, BakedMap::Unit, Meta::ExtIridescence};
        case PbrInput::IridescenceThickness: return {MTS_IridescenceThickness, 1u, BakedMap::Range, Meta::ExtIridescence};
        case PbrInput::SheenColor: return {MTS_SheenColor, 0u, BakedMap::Unit, Meta::ExtSheen};
        case PbrInput::SheenRoughness: return {MTS_SheenRoughness, 3u, BakedMap::Unit, Meta::ExtSheen};
        case PbrInput::Clearcoat: return {MTS_Clearcoat, 0u, BakedMap::Unit, Meta::ExtClearcoat};
        case PbrInput::ClearcoatRoughness: return {MTS_ClearcoatRoughness, 1u, BakedMap::Unit, Meta::ExtClearcoat};
        case PbrInput::ClearcoatNormal: return {MTS_ClearcoatNormal, 0u, BakedMap::Normal, Meta::ExtClearcoat};
        case PbrInput::Emissive: return {MTS_Emissive, 0u, BakedMap::Bounded, 0u};
        case PbrInput::Thickness: return {MTS_VolumeThickness, 1u, BakedMap::Range, Meta::ExtVolume};
        case PbrInput::AnisotropyStrength: return {MTS_Anisotropy, 2u, BakedMap::Unit, Meta::ExtAnisotropy};
        // Bake direction rotation into the texture.
        case PbrInput::AnisotropyRotation: return {MTS_Anisotropy, 0u, BakedMap::Direction, Meta::ExtAnisotropy};
        case PbrInput::Transmission: return {MTS_Transmission, 0u, BakedMap::Unit, Meta::ExtTransmission};
        case PbrInput::DiffuseTransmission: return {MTS_DiffuseTransmission, 3u, BakedMap::Unit, Meta::ExtDiffuseTransmission};
        case PbrInput::DiffuseTransmissionColor: return {MTS_DiffuseTransmissionColor, 0u, BakedMap::Unit, Meta::ExtDiffuseTransmission};
        case PbrInput::Ior: return {MTS_Count, 0u, BakedMap::Uniform, Meta::ExtIor};
        case PbrInput::FilmIor: return {MTS_Count, 0u, BakedMap::Uniform, Meta::ExtIridescence};
        case PbrInput::EmissiveStrength: return {MTS_Count, 0u, BakedMap::Uniform, Meta::ExtEmissiveStrength};
        case PbrInput::Dispersion: return {MTS_Count, 0u, BakedMap::Uniform, Meta::ExtDispersion};
        case PbrInput::AttenuationDistance: return {MTS_Count, 0u, BakedMap::Uniform, Meta::ExtVolume};
        case PbrInput::AttenuationColor: return {MTS_Count, 0u, BakedMap::Uniform, Meta::ExtVolume};
        default: return {MTS_Count};
    }
}

struct PackedImage {
    std::vector<uint8_t> Rgba;
    uint32_t Width, Height;
    graph::BakedInputs Inputs;
};
// Replace computed factors and textures together and preserve other factors by setting shared channels to one.
// Divide bounded inputs by maxima above one and thickness by its full range.
std::vector<std::pair<uint32_t, PackedImage>> PackBaked(const graph::BakedMaterial &baked, PBRMaterial &pbr, MaterialSourceMeta &meta) {
    std::vector<std::pair<uint32_t, PackedImage>> images;
    const auto computes = [&](PbrInput input) { return std::ranges::contains(baked.Inputs, input, &graph::BakedInput::Input); };
    for (const auto &held : baked.Inputs) {
        const auto &input = *held;
        const auto target = BakedTargetOf(input.Input);
        meta.ExtensionPresence |= target.Extension;
        if (target.Slot == MTS_Count) continue;
        auto it = std::ranges::find(images, target.Slot, &std::pair<uint32_t, PackedImage>::first);
        if (it == images.end()) it = images.insert(images.end(), {target.Slot, PackedImage{std::vector<uint8_t>(size_t(input.Width) * input.Height * 4u, 255u), input.Width, input.Height, {}}});
        it->second.Inputs.push_back(&input);
        auto &rgba = it->second.Rgba;
        // Alpha stays linear even for sRGB textures.
        const bool srgb = MaterialTextureSlots[target.Slot].Srgb;
        const float largest = target.Map == BakedMap::Bounded || target.Map == BakedMap::Range ? std::ranges::max(input.Texels) : 0.f;
        const float divisor = target.Map == BakedMap::Bounded ? std::max(largest, 1.f) : target.Map == BakedMap::Range && largest > 0.f ? largest :
                                                                                                                                          1.f;
        const auto texels = size_t(input.Width) * input.Height;
        ParallelRanges(texels, uint32_t(std::clamp<size_t>(texels >> 16u, 1u, 64u)), [&](size_t first, size_t last) {
            for (size_t t = first; t < last; ++t) {
                const auto *value = input.Texels.data() + t * input.Components;
                auto *texel = rgba.data() + t * 4u + target.Channel;
                if (target.Map == BakedMap::Normal) {
                    const auto n = numeric::Normalize(vec3{value[0], value[1], value[2]});
                    for (uint32_t c = 0; c < 3u; ++c) texel[c] = ChannelByte(n[c] * .5f + .5f, srgb);
                } else if (target.Map == BakedMap::Direction) {
                    texel[0] = ChannelByte(std::cos(value[0]) * .5f + .5f, srgb);
                    texel[1] = ChannelByte(std::sin(value[0]) * .5f + .5f, srgb);
                } else {
                    for (uint32_t c = 0; c < input.Components; ++c) texel[c] = ChannelByte(value[c] / divisor, srgb && target.Channel + c < 3u);
                }
            }
        });
        // Keep HDR gain on emission strength and map thickness from zero to its full range.
        if (input.Input == PbrInput::IridescenceThickness) pbr.Iridescence.ThicknessMinimum = 0;
        if (input.Input == PbrInput::Emissive) pbr.EmissiveStrength *= divisor;
        float scale = divisor;
        if (target.Map == BakedMap::Range) scale = largest;
        if (target.Map == BakedMap::Direction) scale = 0.f;
        if (input.Input == PbrInput::Emissive) scale = 1.f;
        VisitSurfaceValue(pbr, input.Input, [&]<class T>(T &factor, auto *) { factor = T{scale}; });
    }
    // Default anisotropy direction corresponds to zero rotation.
    if (computes(PbrInput::AnisotropyStrength) && !computes(PbrInput::AnisotropyRotation)) {
        auto &rgba = std::ranges::find(images, uint32_t(MTS_Anisotropy), &std::pair<uint32_t, PackedImage>::first)->second.Rgba;
        for (size_t t = 0; t < rgba.size(); t += 4u) rgba[t + 1u] = ChannelByte(.5f, false);
    }
    return images;
}

struct TexelChannel {
    ::TextureInfo Texture;
    uint32_t Channel;
};
// Missing source channels default to one and turn scales values about the midpoint.
struct RepackedSlot {
    uint32_t Slot;
    std::array<std::optional<TexelChannel>, 4> Channels{};
    std::array<float, 4> Turns{1, 1, 1, 1};
};
// `srgb` tells whether the exported file of a read's image holds sRGB colors.
std::vector<RepackedSlot> RepackedSlots(PBRMaterial &m, auto &&srgb) {
    std::vector<RepackedSlot> slots;
    const auto read = [](const TextureChannel &t) { return t.Texture.Slot == InvalidSlot ? std::nullopt : std::optional{TexelChannel{t.Texture, uint32_t(t.Channel)}}; };
    const auto packed = [&](const TextureChannel &t, ColorChannel channel) { return t.Texture.Slot == InvalidSlot || (t.Channel == channel && (channel == ColorChannel::Alpha || !srgb(t.Texture))); };
    const auto shares = [](const ::TextureInfo &a, const ::TextureInfo &b) { return a.Slot == InvalidSlot ? b.Slot == InvalidSlot : a == b; };
    if ((m.BaseColorTexture.Slot != InvalidSlot && !srgb(m.BaseColorTexture)) || (m.AlphaMode != MaterialAlphaMode::Opaque && !(shares(m.OpacityTexture.Texture, m.BaseColorTexture) && packed(m.OpacityTexture, ColorChannel::Alpha)))) {
        auto &slot = slots.emplace_back(RepackedSlot{MTS_BaseColor});
        for (uint32_t c = 0; c < 3u && m.BaseColorTexture.Slot != InvalidSlot; ++c) slot.Channels[c] = TexelChannel{m.BaseColorTexture, c};
        slot.Channels[3] = read(m.OpacityTexture);
    }
    if (!(shares(m.MetallicTexture.Texture, m.RoughnessTexture.Texture) && packed(m.MetallicTexture, ColorChannel::Blue) && packed(m.RoughnessTexture, ColorChannel::Green))) {
        auto &slot = slots.emplace_back(RepackedSlot{MTS_MetallicRoughness});
        slot.Channels[1] = read(m.RoughnessTexture);
        slot.Channels[2] = read(m.MetallicTexture);
    }
    // The color and vector slots, which hold every channel of one texture
    std::bitset<MTS_Count> whole;
    whole.set();
    whole.reset(MTS_BaseColor);
    ForEachTextureChannel(m, [&](const TextureChannel &t, ColorChannel channel) {
        const auto slot = uint32_t(std::ranges::find_if(MaterialTextureSlots, [&](const auto &info) { return &info.Get(m) == &t.Texture; }) - MaterialTextureSlots.begin());
        if (slot < MTS_Count) whole.reset(slot);
        if (packed(t, channel) || &t == &m.OpacityTexture || &t == &m.MetallicTexture || &t == &m.RoughnessTexture) return;
        slots.emplace_back(RepackedSlot{slot}).Channels[uint32_t(channel)] = read(t);
    });
    const auto all = [](const ::TextureInfo &t) { return std::array<std::optional<TexelChannel>, 4>{TexelChannel{t, 0u}, TexelChannel{t, 1u}, TexelChannel{t, 2u}, TexelChannel{t, 3u}}; };
    // Use the larger normal scale for both axes and bake their ratios into the texture.
    for (const auto &[slot, texture, scale] : {std::tuple{uint32_t(MTS_Normal), &m.NormalTexture, &m.NormalScale}, {uint32_t(MTS_ClearcoatNormal), &m.Clearcoat.NormalTexture, &m.Clearcoat.NormalScale}}) {
        if (texture->Slot == InvalidSlot || scale->x == scale->y) continue;
        const float larger = std::max(std::abs(scale->x), std::abs(scale->y));
        slots.emplace_back(RepackedSlot{slot, all(*texture), {scale->x / larger, scale->y / larger, 1, 1}});
        *scale = vec2{larger};
        whole.reset(slot);
    }
    for (uint32_t slot = 0; slot < MTS_Count; ++slot) {
        const auto &texture = MaterialTextureSlots[slot].Get(m);
        if (whole[slot] && texture.Slot != InvalidSlot && srgb(texture) != MaterialTextureSlots[slot].Srgb) slots.push_back({slot, all(texture)});
    }
    return slots;
}
} // namespace

BakeStorage StorageOf(PbrInput input) {
    const auto target = BakedTargetOf(input);
    if (target.Slot != MTS_Count) return BakeStorage::Texture;
    return target.Map == BakedMap::Uniform ? BakeStorage::Uniform : BakeStorage::None;
}

std::optional<std::string> BakeConflict(const state::Registry &r, state::Entity material, std::span<const PbrInput> computed) {
    const auto &record = r.get<const Material>(material);
    auto pbr = r.Resources.get<const MaterialRecords>().GetSpan<PBRMaterial>()[record.Index];
    const auto computes = [&](PbrInput input) { return std::ranges::contains(computed, input); };
    const auto textured = [&](uint32_t slot) { return MaterialTextureSlots[slot].Get(pbr).Slot != InvalidSlot; };
    const auto shares = [&](uint32_t slot, PbrInput a, PbrInput b) { return computes(a) != computes(b) && textured(slot); };
    if (shares(MTS_MetallicRoughness, PbrInput::Metallic, PbrInput::Roughness)) return std::format("Material '{}' computes one of metallic and roughness and holds a texture for the other", record.Name);
    if (shares(MTS_Anisotropy, PbrInput::AnisotropyStrength, PbrInput::AnisotropyRotation)) return std::format("Material '{}' computes one of anisotropy strength and rotation and holds a texture for the other", record.Name);
    if (shares(MTS_BaseColor, PbrInput::BaseColor, PbrInput::Alpha) && (pbr.AlphaMode != MaterialAlphaMode::Opaque || computes(PbrInput::Alpha))) return std::format("Material '{}' computes one of base color and alpha and holds a base color texture for the other", record.Name);
    return {};
}

static std::expected<void, std::string> WriteGltf(const std::filesystem::path &path, const state::Registry &r, SaveOptions options, const SurfaceInputs &surfaces) {
    const auto mesh_of = [&](state::Entity e) {
        const auto it = surfaces.find(e);
        return it == surfaces.end() ? GetMesh(r, e) : Mesh{r.Resources.get<const MeshStore>(), it->second};
    };
    const profile::CpuScope scope{"SaveGltf"};
    const auto authored = [&](state::Entity e) {
        if (r.all_of<TransformStack>(e)) return ToTransform(*LocalAffine(r, e, LocalPose::Authored));
        return r.get<const Transform>(e);
    };
    const auto &meshes = r.Resources.get<const MeshStore>();
    const auto &pipelines = GetMeshPipelines(r);

    const auto ordered_by_source = [&](const auto &view, auto &&index_of) {
        auto ordered = std::ranges::to<std::vector<state::Entity>>(view);
        std::ranges::stable_sort(ordered, {}, [&](state::Entity e) { return index_of(e).value_or(std::numeric_limits<uint32_t>::max()); });
        return ordered;
    };
    const auto source_index = [&](state::Entity e) -> std::optional<uint32_t> {
        const auto *index = r.try_get<const SourceIndex>(e);
        return index ? std::optional{index->Value} : std::nullopt;
    };

    const auto *src_assets = r.try_get<const gltf::SourceAssets>(state::Document);
    static const gltf::SourceAssets EmptySourceAssets{};
    const auto &sa = src_assets ? *src_assets : EmptySourceAssets;
    const auto material_count = r.Resources.get<const MaterialRecords>().Count<PBRMaterial>();
    const auto material_entities = MaterialsByIndex(r);

    std::unordered_map<state::Entity, uint32_t> mesh_entity_to_index;
    uint32_t mesh_count = 0;
    for (const auto [e, _, layout] : r.view<const EvaluatedMesh, const MeshSourceLayout>().each()) {
        mesh_entity_to_index[e] = layout.Index;
        mesh_count = std::max(mesh_count, layout.Index + 1u);
    }
    // One glTF mesh holds all parts of a source mesh while each object of its first part has the others in place below it.
    // The node of that object replaces theirs, and any other part exports as its own mesh.
    std::set<state::Entity> replaced;
    {
        std::unordered_map<state::Entity, std::vector<state::Entity>> objects;
        for (const auto [e, geometry, _] : r.view<const ObjectGeometry, const ObjectKind>(state::Documents).each()) objects[geometry.Entity].push_back(e);
        std::unordered_map<uint32_t, state::Entity> firsts;
        for (const auto part : SortedEntities(r.view<const EvaluatedMesh, const MeshSourceLayout>())) {
            const auto first = firsts.try_emplace(mesh_entity_to_index.at(part), part).first->second;
            if (first == part) continue;
            const auto in_place = [&](state::Entity e) {
                const auto parent = ParentOrNull(r, e);
                const auto *shown = parent != state::Null ? r.try_get<const ObjectGeometry>(parent) : nullptr;
                const Children children{&r, e};
                return shown && shown->Entity == first && !r.any_of<GltfNode, AnimationClips, Visibility>(e) && children.begin() == children.end() && authored(e) == Transform{};
            };
            if (objects[part].size() == objects[first].size() && std::ranges::all_of(objects[part], in_place)) replaced.insert_range(objects[part]);
            else mesh_entity_to_index[part] = mesh_count++;
        }
    }
    for (const auto e : r.view<const EvaluatedMesh>()) {
        if (!mesh_entity_to_index.contains(e)) mesh_entity_to_index[e] = mesh_count++;
    }
    for (const auto [mesh, owned] : r.view<const graph::GraphOwnedMesh>().each()) {
        if (SurfaceMesh(r, mesh) != mesh) continue;
        if (r.valid(owned.MeshEntity) && !mesh_entity_to_index.contains(owned.MeshEntity)) mesh_entity_to_index[owned.MeshEntity] = mesh_count++;
    }

    struct MeshEntitySet {
        std::vector<state::Entity> Triangles, Lines, Points;
        std::string Name;
    };
    std::vector<MeshEntitySet> mesh_groups(mesh_count);
    for (const auto &[entity, idx] : mesh_entity_to_index) {
        auto &g = mesh_groups[idx];
        const auto *layout = r.try_get<const MeshSourceLayout>(entity);
        const auto mesh = mesh_of(entity);
        if (mesh.FaceCount()) {
            g.Triangles.push_back(surfaces.contains(entity) ? entity : SurfaceMesh(r, entity));
            if (r.Resources.get<const MeshStore>().Get(mesh.GetStoreId()).SkinGroups && graph::TerminalSurface(r, entity) != state::Null)
                std::println(stderr, "Warning: glTF applies skinning to the refined vertices. Bends may differ from skinning the subdivision cage.");
        } else if (mesh.EdgeCount()) g.Lines.push_back(entity);
        else g.Points.push_back(entity);
        if (g.Name.empty() && layout) g.Name = layout->Name;
    }
    for (auto &group : mesh_groups) {
        std::ranges::sort(group.Triangles);
        std::ranges::sort(group.Lines);
        std::ranges::sort(group.Points);
    }

    const auto node_of = [&](auto member) {
        return [&, member](state::Entity e) { const auto *node = r.try_get<const GltfNode>(e); return node ? node->*member : std::nullopt; };
    };
    std::vector<state::Entity> camera_entities;
    for (const auto e : r.view<const CameraOptics>()) camera_entities.emplace_back(e);
    const auto camera_entities_ordered = ordered_by_source(camera_entities, node_of(&GltfNode::Camera));
    // Export area light nodes without lights because KHR_lights_punctual supports only directional, point and spot lights.
    std::vector<state::Entity> light_entities;
    for (const auto [e, light] : r.view<const SceneLight>().each()) {
        if (IsPunctual(light.Type)) light_entities.emplace_back(e);
        else std::println(stderr, "Warning: light '{}' has no glTF punctual representation. Its node exports without a light.", GetName(r, e));
    }
    const auto light_entities_ordered = ordered_by_source(light_entities, node_of(&GltfNode::Light));
    std::unordered_map<state::Entity, uint32_t> camera_entity_to_index, light_entity_to_index;
    for (uint32_t i = 0; i < camera_entities_ordered.size(); ++i) camera_entity_to_index[camera_entities_ordered[i]] = i;
    for (uint32_t i = 0; i < light_entities_ordered.size(); ++i) light_entity_to_index[light_entities_ordered[i]] = i;

    struct ExportNode {
        // Use the lowest entity ID per source index for transform, name, physics and audio.
        state::Entity Entity{state::Null};
        std::vector<state::Entity> Instances;
        std::optional<uint32_t> Parent;
        // Merge each parent's scene-ordered children by source sibling order and append offset colliders last.
        std::vector<uint32_t> Children;
        std::optional<uint32_t> OffsetChild;
        state::Entity OffsetOwner{state::Null};
        const PlacedNode *Placed{};
        bool AnimatedVisibility{};
        size_t Root{}; // Outermost glTF node after expanding the local transform
    };
    const auto visible = [&](state::Entity e) {
        const auto *v = r.try_get<const Visibility>(e);
        const auto source = PlacedSource(r, e);
        if (!v && !r.all_of<AnimationClips>(source)) return true;
        return RestOf(r, source, v ? *v : Visibility{}).Visible != 0;
    };
    std::vector<ExportNode> nodes;
    std::unordered_map<state::Entity, uint32_t> node_index_of;
    const auto scene_order = SceneOrder(r);
    {
        std::map<uint32_t, std::vector<state::Entity>> entities_by_source;
        for (const auto [e, node] : r.view<const GltfNode>().each()) {
            if (node.Index) entities_by_source[*node.Index].emplace_back(e);
        }
        // A single EXT_mesh_gpu_instancing node shares its mesh, parent and visibility channels.
        const auto split_instances = [&](std::span<const state::Entity> entities) {
            const auto instances = entities | std::views::filter([&](state::Entity e) { return !r.all_of<BoneIndex>(e); }) | std::ranges::to<std::vector>();
            if (instances.size() < 2 || !r.all_of<ObjectKind, ObjectGeometry>(instances.front())) return false;
            const auto group = [&](auto e) { return std::tuple{GetMeshEntity(r, e), ParentOrNull(r, e), visible(e)}; };
            const auto first = group(instances.front());
            for (auto e : instances) {
                if (const auto *clips = r.try_get<const AnimationClips>(e))
                    for (const auto &clip : clips->Clips)
                        if (clip.Find(animation::Target<&Visibility::Visible>())) return true;
                if (e != instances.front() && group(e) != first) return true;
            }
            return false;
        };
        // A mesh on a joint shares the joint's node while it rests on the joint's bone or the bone follows it.
        for (auto &entities : entities_by_source | std::views::values) {
            std::ranges::sort(entities);
            const auto bone = [&](state::Entity e) { return r.all_of<BoneIndex>(e) && std::ranges::contains(entities, e); };
            if (std::ranges::none_of(entities, bone)) continue;
            const auto follows = [&](state::Entity b, state::Entity e) {
                const auto *constraints = r.try_get<const BoneConstraints>(b);
                return constraints && std::ranges::contains(constraints->Stack, e, &BoneConstraint::TargetEntity);
            };
            const auto object = [&](state::Entity e) { return r.all_of<ObjectKind>(e); };
            const auto shares = [&](state::Entity e) {
                if (!object(e) || std::ranges::any_of(entities, [&](state::Entity b) { return follows(b, e); })) return true;
                return bone(ParentOrNull(r, e)) && !r.all_of<TransformStack>(e) && r.get<const Transform>(e) == Transform{} && !TransformKeys{r.try_get<const AnimationClips>(e)}.Base();
            };
            entities = entities | std::views::filter(shares) | std::ranges::to<std::vector>();
            if (split_instances(entities)) std::erase_if(entities, object);
        }
        std::unordered_map<uint32_t, uint32_t> source_to_dense;
        for (auto &[source, entities] : entities_by_source) {
            const bool split = split_instances(entities);
            source_to_dense[source] = uint32_t(nodes.size());
            for (const auto e : entities) {
                if (split || e == entities.front()) nodes.emplace_back().Entity = e;
                node_index_of[e] = uint32_t(nodes.size() - 1);
                const auto *kind = r.try_get<const ObjectKind>(e);
                if (split || (kind && kind->Value != ObjectType::Armature && r.all_of<Transform>(e))) nodes.back().Instances.push_back(e);
            }
        }
        for (const auto [e, kind] : r.view<const ObjectKind>(state::Documents).each()) {
            if (!r.all_of<Transform>(e) || replaced.contains(e)) continue;
            if (node_index_of.contains(e)) continue;
            if (kind.Value == ObjectType::Armature) {
                const auto &arm = r.get<const ArmatureObject>(e);
                if (std::ranges::any_of(arm.BoneEntities, [&](state::Entity bone) { return r.all_of<GltfNode>(bone); })) continue;
            }
            node_index_of[e] = uint32_t(nodes.size());
            nodes.push_back({.Entity = e, .Instances = {e}});
        }
        for (const auto bone : SortedEntities(r.view<const BoneIndex>(state::Documents))) {
            if (node_index_of.contains(bone)) continue;
            node_index_of[bone] = uint32_t(nodes.size());
            nodes.emplace_back().Entity = bone;
        }
        // Export block entities in placement and node order under the owner or composed parent.
        // Preserve the placement transform even for empty geometry.
        const auto entity_nodes = uint32_t(nodes.size());
        for (const auto owner : SortedEntities(r.view<const PlacedEntities>())) {
            const auto owner_node = node_index_of.find(owner);
            if (owner_node == node_index_of.end()) continue;
            const auto &placed = r.get<const PlacedEntities>(owner);
            const auto &block = r.BlockAt(placed.First);
            std::vector<uint32_t> node_of(placed.Nodes.size());
            for (uint32_t p = 0; p < block.Count; ++p) {
                std::ranges::fill(node_of, InvalidOffset);
                for (uint32_t k = 0; k < placed.Nodes.size(); ++k) {
                    const auto &node = placed.Nodes[k];
                    const auto parent = node.Parent == InvalidOffset ? owner_node->second : node_of[node.Parent];
                    const auto e = r.BlockEntity(block, k, p);
                    if (parent == InvalidOffset) continue;
                    if (replaced.contains(node.Source) && node.Parent != InvalidOffset && placed.Nodes[node.Parent].Source == ParentOrNull(r, node.Source)) continue;
                    if (node.At != InvalidOffset) {
                        if (const auto *geometry = r.try_get<const ObjectGeometry>(node.Source); geometry && SurfaceMesh(r, geometry->Entity) != geometry->Entity) continue;
                        nodes.push_back({.Entity = e, .Parent = parent, .Placed = &node});
                    } else if (r.all_of<BoneIndex>(e) || (r.all_of<ObjectKind>(e) && r.all_of<Transform>(e) && !r.all_of<SubElementOf>(e))) {
                        nodes.push_back({.Entity = e, .Instances = {e}, .Parent = parent});
                    } else {
                        continue;
                    }
                    node_of[k] = node_index_of[e] = uint32_t(nodes.size() - 1u);
                }
            }
        }
        const auto placed_nodes = uint32_t(nodes.size());
        struct Child {
            state::Entity Parent;
            uint32_t Order, Sibling, Node;
        };
        std::vector<std::vector<Child>> children(nodes.size());
        const auto child_of = [&](uint32_t ni, std::optional<uint32_t> sibling) {
            const auto e = nodes[ni].Entity;
            return Child{ParentOrNull(r, e), scene_order[state::Index(e)], sibling.value_or(UINT32_MAX), ni};
        };
        for (uint32_t ni = 0; ni < entity_nodes; ++ni) {
            const auto e = nodes[ni].Entity;
            if (r.all_of<ResetTransform>(e)) continue;
            const auto *node = r.try_get<const GltfNode>(e);
            auto &parent = nodes[ni].Parent;
            if (node && node->Parent) {
                const auto it = source_to_dense.find(*node->Parent);
                if (it != source_to_dense.end()) parent = it->second;
            }
            // Use the edited hierarchy for scene objects. Only stubs and skeleton links need source parents.
            if (!node || (r.all_of<ObjectKind>(e) && !r.any_of<BoneIndex, ArmatureModifier>(e))) {
                const auto it = node_index_of.find(ParentOrNull(r, e));
                if (it == node_index_of.end()) parent.reset();
                // A mesh resting on its joint keeps the joint's source parent.
                else if (it->second != ni) parent = it->second;
            }
            if (parent) children[*parent].push_back(child_of(ni, node ? node->Sibling : std::nullopt));
        }
        for (uint32_t ni = 0; ni < placed_nodes; ++ni) {
            const auto *cs = r.try_get<const ColliderShape>(nodes[ni].Entity);
            if (!cs || cs->LocalOffset == vec3{0}) continue;
            const auto child = uint32_t(nodes.size());
            nodes[ni].OffsetChild = child;
            auto &node = nodes.emplace_back();
            node.Parent = ni;
            node.OffsetOwner = nodes[ni].Entity;
        }
        for (uint32_t ni = 0; ni < children.size(); ++ni) {
            auto &listed = children[ni];
            std::ranges::sort(listed, {}, [](const Child &c) { return std::tuple{state::Integral(c.Parent), c.Order, c.Sibling}; });
            std::vector<std::pair<size_t, size_t>> runs;
            for (size_t begin = 0; begin < listed.size();) {
                auto end = begin + 1u;
                while (end < listed.size() && listed[end].Parent == listed[begin].Parent) ++end;
                runs.emplace_back(begin, end);
                begin = end;
            }
            while (true) {
                const auto next = std::ranges::min_element(runs, {}, [&](const auto &run) { return run.first < run.second ? std::pair{false, listed[run.first].Sibling} : std::pair{true, 0u}; });
                if (next == runs.end() || next->first == next->second) break;
                nodes[ni].Children.emplace_back(listed[next->first++].Node);
            }
            if (nodes[ni].OffsetChild) nodes[ni].Children.emplace_back(*nodes[ni].OffsetChild);
        }
        for (uint32_t ni = entity_nodes; ni < placed_nodes; ++ni) nodes[*nodes[ni].Parent].Children.emplace_back(ni);
    }

    fastgltf::Asset asset;
    std::vector<float> light_scales;
    light_scales.reserve(light_entities_ordered.size());
    asset.lights.reserve(light_entities_ordered.size());
    for (const auto entity : light_entities_ordered) {
        const auto *node = r.try_get<const GltfNode>(entity);
        const auto pl = RestOf<SceneLight>(r, entity);
        if (pl.SmoothCone || pl.Focus || pl.Profile || pl.Diffuse != 1 || pl.Specular != 1 || !pl.Shadows || pl.ShadowDistance >= 0 || pl.ShadowColor != vec3{} || r.all_of<LightLinks>(entity))
            std::println(stderr, "Warning: glTF uses punctual cone falloff and omits light shaping, influence and shadow rules on '{}'.", GetName(r, entity));
        if (pl.Type == LightType::Directional ? pl.AngularDiameter > 0 : !pl.Ideal && pl.Radius > 0) std::println(stderr, "Warning: light '{}' exports with zero size because glTF punctual lights have no size.", GetName(r, entity));
        light_scales.push_back(LightColorScale(r, entity, pl));
        asset.lights.emplace_back(ConvertLightToFg(pl, light_scales.back(), node ? node->LightName : std::string_view{}));
    }

    asset.defaultScene = 0;
    const auto scenes_ordered = OrderedScenes(r);
    const auto acting_scene = FrameScene(r);
    // Share image lights only when rest state and animation match.
    std::vector<state::Entity> image_light_scenes;
    for (const auto scene : scenes_ordered) {
        if (scene == acting_scene) asset.defaultScene = asset.scenes.size();
        auto &out = asset.scenes.emplace_back(fastgltf::Scene{.name = r.get<const Name>(scene).Value});
        for (uint32_t ni = 0; ni < nodes.size(); ++ni) {
            const auto entity = nodes[ni].Entity;
            if (entity == state::Null || nodes[ni].Parent || !InScene(r, entity, scene)) continue;
            out.nodeIndices.emplace_back(ni);
        }
        std::ranges::sort(out.nodeIndices, {}, [&](size_t ni) { return scene_order[state::Index(nodes[ni].Entity)]; });

        const auto *light = r.try_get<const ImageLight>(scene);
        if (!light) continue;
        const auto *prefiltered = std::get_if<PrefilteredImageLight>(&light->Source);
        if (!prefiltered) {
            std::println(stderr, "Warning: the image light of scene '{}' is not a set of prefiltered cubemaps, which glTF cannot store. The scene exports without an image light.", GetName(r, scene));
            continue;
        }
        if (!std::ranges::all_of(std::views::join(prefiltered->SpecularImagesByMip), [&](state::Entity face) { return r.valid(face) && r.all_of<Image>(face); })) {
            std::println(stderr, "Warning: the image light of scene '{}' lacks a face image. The scene exports without an image light.", GetName(r, scene));
            continue;
        }
        const auto rest = RestOf<ImageLight>(r, scene);
        const auto *clips = r.try_get<const AnimationClips>(scene);
        const auto first = std::ranges::find_if(image_light_scenes, [&](state::Entity other) {
            const auto *other_clips = r.try_get<const AnimationClips>(other);
            return RestOf<ImageLight>(r, other) == rest && (clips && other_clips ? clips->Clips == other_clips->Clips : clips == other_clips);
        });
        out.imageBasedLightIndex = size_t(first - image_light_scenes.begin());
        if (first == image_light_scenes.end()) image_light_scenes.emplace_back(scene);
    }

    std::unordered_map<state::Entity, uint32_t> physics_material_to_index, joint_description_to_index, collision_filter_to_index;
    {
        const auto mat_view = r.view<const PhysicsMaterial>();
        for (const auto e : ordered_by_source(mat_view, source_index)) {
            const auto &pm = r.get<const PhysicsMaterial>(e);
            physics_material_to_index[e] = asset.physicsMaterials.size();
            asset.physicsMaterials.emplace_back(fastgltf::PhysicsMaterial{
                .staticFriction = pm.StaticFriction,
                .dynamicFriction = pm.DynamicFriction,
                .restitution = pm.Restitution,
                .frictionCombine = FromCombineMode(pm.FrictionCombine),
                .restitutionCombine = FromCombineMode(pm.RestitutionCombine),
            });
        }
        const auto jd_view = r.view<const ::JointDescription>();
        for (const auto e : ordered_by_source(jd_view, source_index)) {
            const auto &jd = r.get<const ::JointDescription>(e);
            std::vector<fastgltf::JointLimit> limits;
            limits.reserve(jd.Limits.size());
            for (const auto &lim : jd.Limits) {
                fastgltf::inplace_vector<uint8_t, 3> linear_axes;
                for (const auto a : lim.LinearAxes) linear_axes.emplace_back(a);
                fastgltf::inplace_vector<uint8_t, 3> angular_axes;
                for (const auto a : lim.AngularAxes) angular_axes.emplace_back(a);
                limits.emplace_back(fastgltf::JointLimit{
                    .linearAxes = std::move(linear_axes),
                    .angularAxes = std::move(angular_axes),
                    .min = ToFgOpt<fastgltf::num>(lim.Min),
                    .max = ToFgOpt<fastgltf::num>(lim.Max),
                    .stiffness = ToFgOpt<fastgltf::num>(lim.Stiffness),
                    .damping = lim.Damping,
                });
            }
            std::vector<fastgltf::JointDrive> drives;
            drives.reserve(jd.Drives.size());
            for (const auto &drv : jd.Drives) {
                drives.emplace_back(fastgltf::JointDrive{
                    .type = drv.Type == PhysicsDriveType::Angular ? fastgltf::DriveType::Angular : fastgltf::DriveType::Linear,
                    .mode = drv.Mode == PhysicsDriveMode::Acceleration ? fastgltf::DriveMode::Acceleration : fastgltf::DriveMode::Force,
                    .axis = drv.Axis,
                    .maxForce = drv.MaxForce,
                    .positionTarget = drv.PositionTarget,
                    .velocityTarget = drv.VelocityTarget,
                    .stiffness = drv.Stiffness,
                    .damping = drv.Damping,
                });
            }
            joint_description_to_index[e] = asset.physicsJoints.size();
            asset.physicsJoints.emplace_back(fastgltf::PhysicsJoint{.limits = std::move(limits), .drives = std::move(drives)});
        }
        const auto resolve_system_names = [&](std::span<const state::Entity> systems) {
            std::vector<std::string> out;
            out.reserve(systems.size());
            for (const auto se : systems) {
                if (const auto *cs = r.try_get<const CollisionSystem>(se)) out.emplace_back(cs->Name);
            }
            return out;
        };
        const auto cf_view = r.view<const CollisionFilter>();
        for (const auto e : ordered_by_source(cf_view, source_index)) {
            const auto &f = r.get<const CollisionFilter>(e);
            collision_filter_to_index[e] = asset.collisionFilters.size();
            fastgltf::CollisionFilter out{.collisionSystems = resolve_system_names(f.Systems)};
            if (f.Mode == CollideMode::Allowlist) out.collideWithSystems = resolve_system_names(f.CollideSystems);
            else if (f.Mode == CollideMode::Blocklist) out.notCollideWithSystems = resolve_system_names(f.CollideSystems);
            asset.collisionFilters.emplace_back(std::move(out));
        }
    }

    fastgltf::optional<fastgltf::Version> min_version;
    if (fastgltf::Version v; std::sscanf(sa.MinVersion.c_str(), "%u.%u", &v.major, &v.minor) == 2) min_version = v;
    asset.assetInfo = fastgltf::AssetInfo{
        .copyright = sa.Copyright,
        .generator = sa.Generator,
        .minVersion = min_version,
        .extras = sa.AssetExtras,
        .extensions = sa.AssetExtensions,
    };

    std::vector<std::byte> bin;
    std::vector<fastgltf::BufferView> bufferViews;
    std::vector<fastgltf::Accessor> accessors;

    const auto AddBufferView = [&](std::span<const std::byte> data, std::optional<uint32_t> stride = {}, std::optional<fastgltf::BufferTarget> target = {}) {
        const auto offset = bin.size();
        bin.insert(bin.end(), data.begin(), data.end());
        while (bin.size() % 4 != 0) bin.emplace_back(std::byte{0});
        bufferViews.emplace_back(fastgltf::BufferView{
            .bufferIndex = 0,
            .byteOffset = offset,
            .byteLength = data.size(),
            .byteStride = ToFgOpt<size_t>(stride),
            .target = ToFgOpt<fastgltf::BufferTarget>(target),
        });
        return bufferViews.size() - 1;
    };

    const auto AddAccessor = [&](std::span<const std::byte> data, fastgltf::Accessor accessor, std::optional<fastgltf::BufferTarget> target = {}, std::optional<uint32_t> stride = {}) {
        accessor.bufferViewIndex = AddBufferView(data, stride, target);
        accessors.push_back(std::move(accessor));
        return accessors.size() - 1;
    };
    const auto AddDataAccessor = [&]<typename T>(std::span<const T> data, std::optional<fastgltf::BufferTarget> target = {}) {
        using Traits = fastgltf::ElementTraits<T>;
        return AddAccessor(std::as_bytes(data), {.count = data.size(), .type = Traits::type, .componentType = Traits::enum_component_type}, target);
    };

    const auto AddPositionAccessor = [&](std::span<const vec3> data) {
        const auto index = AddDataAccessor(data, fastgltf::BufferTarget::ArrayBuffer);
        if (!data.empty()) {
            vec3 lo = data.front(), hi = lo;
            for (const vec3 point : data.subspan(1)) {
                lo = Min(lo, point);
                hi = Max(hi, point);
            }
            accessors[index].min = MakeBounds({lo.x, lo.y, lo.z});
            accessors[index].max = MakeBounds({hi.x, hi.y, hi.z});
        }
        return index;
    };

    // All primitives of a mesh use the same numeric type for a custom attribute.
    std::map<uint32_t, fastgltf::ComponentType> integer_components;
    const auto EmitCustom = [&](std::vector<fastgltf::Attribute> &out, uint32_t attribute, const auto &items, auto &&handle_of) {
        const auto &entry = meshes.GetAttribute(attribute);
        constexpr auto target = fastgltf::BufferTarget::ArrayBuffer;
        auto &output = out.emplace_back(fastgltf::Attribute{std::string{entry.NameView()}, 0u});
        if (entry.Type == AttributeType::Int) {
            using Component = fastgltf::ComponentType;
            const auto [it, inserted] = integer_components.try_emplace(attribute, Component::Float);
            const auto values = meshes.AttributeView<int32_t>(attribute);
            if (inserted) {
                int32_t low = 0, high = 0;
                const auto include = [&](uint32_t handle) {
                    low = std::min(low, values[handle]);
                    high = std::max(high, values[handle]);
                };
                if (entry.Domain == AttributeDomain::Vertex) {
                    for (const auto vertex : Mesh{meshes, entry.Record}.vertices()) include(*vertex);
                } else {
                    const auto corners = meshes.GetTriangleCorners(entry.Record);
                    for (uint32_t i = 0; i < 3u * corners.size(); ++i) include(corners[i]);
                }
                if (low >= 0 && high <= UINT16_MAX) it->second = Component::UnsignedShort;
                else if (low >= INT16_MIN && high <= INT16_MAX) it->second = Component::Short;
                else std::println(stderr, "Warning: integer attribute '{}' exceeds glTF vertex integer ranges and exports as floating point.", entry.NameView());
            }
            if (it->second != Component::Float) {
                // Vertex elements start on four-byte boundaries with the 16-bit scalar in the low word.
                std::vector<uint32_t> packed;
                for (const auto &item : items) packed.push_back(uint16_t(values[handle_of(item)]));
                output.accessorIndex = AddAccessor(std::as_bytes(std::span{packed}), {.count = packed.size(), .type = fastgltf::AccessorType::Scalar, .componentType = it->second}, target, sizeof(uint32_t));
                return;
            }
        }
        output.accessorIndex = WithAttributeScalar(entry.Type, [&]<AttributeScalar T>() {
            using Value = std::conditional_t<std::integral<T>, float, T>;
            const auto source = meshes.AttributeView<T>(attribute);
            std::vector<Value> values;
            for (const auto &item : items) values.emplace_back(source[handle_of(item)]);
            return AddDataAccessor(std::span<const Value>{values}, target);
        });
    };

    // Return a mesh's attribute if glTF can write its values, or InvalidOffset. Meshes without faces write only vertex values.
    const auto written_attribute = [&](uint32_t id, std::string_view name, AttributeType type, bool faces) {
        const auto found = meshes.FindAttribute(id, name);
        if (found == InvalidOffset) return InvalidOffset;
        const auto &entry = meshes.GetAttribute(found);
        return entry.Type == type && (entry.Domain == AttributeDomain::Vertex || (faces && entry.Domain != AttributeDomain::Edge)) ? found : InvalidOffset;
    };
    // Write a fourth component only for meshes with opacities.
    const auto EmitColor = [&](std::vector<fastgltf::Attribute> &out, uint32_t color, uint32_t opacity, const auto &items, auto &&handle_of) {
        std::vector<vec3> colors;
        std::vector<vec4> values;
        for (const auto &item : items) {
            const auto rgb = color == InvalidOffset ? std::array{1.f, 1.f, 1.f, 0.f} : AttributeFloats(meshes, color, handle_of(color, item));
            if (opacity == InvalidOffset) colors.push_back({rgb[0], rgb[1], rgb[2]});
            else values.push_back({rgb[0], rgb[1], rgb[2], AttributeFloats(meshes, opacity, handle_of(opacity, item))[0]});
        }
        constexpr auto target = fastgltf::BufferTarget::ArrayBuffer;
        out.emplace_back(fastgltf::Attribute{"COLOR_0", opacity == InvalidOffset ? AddDataAccessor(std::span<const vec3>{colors}, target) : AddDataAccessor(std::span<const vec4>{values}, target)});
    };

    const auto write_sampler = [&](const SourceSampler &sampler) {
        if (sampler.WrapS == TextureWrap::ClampToBlack || sampler.WrapT == TextureWrap::ClampToBlack) {
            std::println(stderr, "Warning: sampler '{}' clamps to black, which glTF cannot store. It exports clamping to the edge.", sampler.Name);
        }
        asset.samplers.emplace_back(fastgltf::Sampler{
            .magFilter = ToFgOpt<fastgltf::Filter>(sampler.MagFilter, FromFilter),
            .minFilter = ToFgOpt<fastgltf::Filter>(sampler.MinFilter, FromFilter),
            .wrapS = FromWrap(sampler.WrapS),
            .wrapT = FromWrap(sampler.WrapT),
            .name = sampler.Name,
        });
    };
    asset.samplers.reserve(sa.Samplers.size());
    for (const auto &sampler : sa.Samplers) write_sampler(sampler);

    std::vector<state::Entity> image_entities;
    AppendDocumentImages(r, image_entities, false);
    std::ranges::sort(image_entities, {}, [&](state::Entity e) { return r.get<const Image>(e).Slot; });
    std::unordered_map<state::Entity, uint32_t> image_index_of;
    std::unordered_map<uint32_t, state::Entity> image_at_slot;
    for (uint32_t i = 0; i < image_entities.size(); ++i) {
        image_index_of.emplace(image_entities[i], i);
        image_at_slot.emplace(r.get<const Image>(image_entities[i]).Slot, image_entities[i]);
    }
    // Floating-point images hold linear values. Those that a color slot reads export with sRGB encoding.
    std::unordered_map<uint32_t, bool> floating;
    for (const auto entity : image_entities) {
        const auto &image = r.get<const Image>(entity);
        if (image.MimeType == MimeType::EXR || image.MimeType == MimeType::HDR) floating.emplace(image.Slot, false);
    }
    for (auto record : r.Resources.get<const MaterialRecords>().GetSpan<PBRMaterial>()) {
        for (const auto &slot : MaterialTextureSlots)
            if (const auto image = floating.find(slot.Get(record).Slot); slot.Srgb && image != floating.end()) image->second = true;
    }
    const auto exports_srgb = [&](const ::TextureInfo &read) {
        const auto image = floating.find(read.Slot);
        return image != floating.end() ? image->second : (read.Sampling & SamplingSrgb) != 0u;
    };
    // Why glTF cannot store the image as it is. A glTF reader ignores an orientation.
    const auto unstorable = [&](const Image &image) -> std::string {
        if (image.MimeType != MimeType::None && FromMimeType(image.MimeType) == fastgltf::MimeType::None) return std::format("is {}, which glTF cannot store", FormatOf(image.MimeType).Name);
        return image.Upright && ImageHeaderOf(r, image).value_or(ImageHeader{}).Orientation != 1u ? "has an orientation, which glTF ignores" : "";
    };
    const auto png_from_source = [&](const Image &image, std::span<const std::byte> encoded) -> std::expected<std::vector<std::byte>, std::string> {
        const auto linear = floating.find(image.Slot);
        if (linear == floating.end()) return DecodeImageRgba8(encoded, image.Name, image.Upright).and_then([&](const DecodedImage &decoded) { return EncodeImagePngRgba8(decoded.Pixels, decoded.Width, decoded.Height, image.Name); });
        const auto decoded = DecodeImageRgba32f(encoded, image.Name);
        if (!decoded) return std::unexpected{decoded.error()};
        std::vector<std::byte> rgba8(decoded->Pixels.size());
        for (size_t i = 0; i < rgba8.size(); ++i) rgba8[i] = std::byte(ChannelByte(decoded->Pixels[i], linear->second && i % 4u != 3u));
        return EncodeImagePngRgba8(rgba8, decoded->Width, decoded->Height, image.Name);
    };
    static const ImageSourceMeta DefaultImageMeta{};
    const bool binary = path.extension() == ".glb";
    std::vector<const std::string *> image_extras;
    std::vector<MimeType> image_types;
    asset.images.reserve(image_entities.size());
    for (const auto entity : image_entities) {
        const auto &image = r.get<const Image>(entity);
        const auto *found_meta = r.try_get<const ImageSourceMeta>(entity);
        const auto &meta = found_meta ? *found_meta : DefaultImageMeta;
        image_extras.push_back(&meta.Extras);
        const auto name = meta.Unnamed ? std::string{} : image.Name;
        const auto reason = unstorable(image);
        const auto mime = image_types.emplace_back(reason.empty() ? image.MimeType : MimeType::PNG);
        // Embed external images in a binary file, so that it stands alone.
        const auto *file = reason.empty() && !binary ? std::get_if<std::string>(&image.Source) : nullptr;
        std::vector<std::byte> storage;
        std::span<const std::byte> bytes;
        if (!file) {
            const auto encoded = EncodedImageBytes(r, image, storage);
            if (!encoded) return std::unexpected{std::format("Image '{}': {}", image.Name, encoded.error())};
            bytes = *encoded;
        }
        if (!reason.empty()) {
            std::println(stderr, "Warning: image '{}' {}. It exports as PNG.", image.Name, reason);
            auto png = png_from_source(image, bytes);
            if (!png) return std::unexpected{std::move(png.error())};
            storage = std::move(*png);
            bytes = storage;
        }
        if (file) {
            const auto source_path = project::ResolveAsset(r, *file);
            std::error_code ec;
            if (!std::filesystem::is_regular_file(source_path, ec)) return std::unexpected{std::format("Image '{}' source '{}' is missing or unavailable.", image.Name, source_path.string())};
            const auto uri_path = source_path.lexically_relative(std::filesystem::absolute(path).parent_path());
            asset.images.emplace_back(fastgltf::Image{
                .data = fastgltf::sources::URI{.fileByteOffset = 0, .uri = fastgltf::box<fastgltf::URI>{fastgltf::encodePercents(uri_path.generic_string())}, .mimeType = meta.DeclaredMimeType ? FromMimeType(image.MimeType) : fastgltf::MimeType::None},
                .name = name,
            });
        } else if (meta.DataUri && !bytes.empty()) {
            const auto data_uri = "data:" + std::string{FormatOf(mime).Mime} + ";base64," + fastgltf::base64::encode(reinterpret_cast<const uint8_t *>(bytes.data()), bytes.size());
            asset.images.emplace_back(fastgltf::Image{
                .data = fastgltf::sources::URI{.fileByteOffset = 0, .uri = fastgltf::box<fastgltf::URI>{data_uri}, .mimeType = fastgltf::MimeType::None},
                .name = name,
            });
        } else {
            constexpr std::array empty_image{std::byte{0}};
            const auto bv = AddBufferView(bytes.empty() ? std::span<const std::byte>{empty_image} : std::span<const std::byte>{bytes});
            asset.images.emplace_back(fastgltf::Image{
                .data = fastgltf::sources::BufferView{.bufferViewIndex = bv, .mimeType = FromMimeType(mime)},
                .name = name,
            });
        }
    }

    // Use extension sources for KTX2, DDS and WebP and the core source otherwise.
    const auto set_source = [&](fastgltf::Texture &texture, state::Entity image) {
        const auto mime = image_types[image_index_of.at(image)];
        auto &index = mime == MimeType::KTX2 ? texture.basisuImageIndex : mime == MimeType::DDS ? texture.ddsImageIndex :
            mime == MimeType::WEBP                                                              ? texture.webpImageIndex :
                                                                                                  texture.imageIndex;
        if (!index) index = image_index_of.at(image);
    };
    // Remap retained textures in both directions when all their images survive.
    const auto present = [&](state::Entity image) { return image_index_of.contains(image); };
    std::vector<uint32_t> written_texture(sa.Textures.size(), InvalidSlot);
    std::vector<std::optional<uint32_t>> texture_sources;
    for (uint32_t t = 0; t < sa.Textures.size(); ++t) {
        const auto &source = sa.Textures[t];
        if (source.Images.empty() || !std::ranges::all_of(source.Images, present)) continue;
        written_texture[t] = uint32_t(asset.textures.size());
        texture_sources.emplace_back(t);
        auto &texture = asset.textures.emplace_back(fastgltf::Texture{.samplerIndex = ToFgOpt<size_t>(source.Sampler), .name = source.Name});
        for (const auto image : source.Images) set_source(texture, image);
    }
    // Use the implicit default or reuse the first matching source sampler before adding a sampler.
    std::map<uint16_t, size_t> added_samplers;
    const auto sampler_of = [&](const TextureSampling &sampling) -> fastgltf::optional<size_t> {
        if (sampling == SamplingOf(nullptr, sampling.Srgb)) return {};
        if (const auto sampler = std::ranges::find_if(sa.Samplers, [&](const SourceSampler &s) { return SamplingOf(&s, sampling.Srgb) == sampling; }); sampler != sa.Samplers.end()) {
            return size_t(sampler - sa.Samplers.begin());
        }
        const auto [sampler, writing] = added_samplers.try_emplace(uint16_t(PackSampling(sampling) & ~SamplingSrgb), asset.samplers.size());
        if (writing) {
            const bool linear_min = sampling.MinFilter == TextureFilter::Linear;
            const auto min = sampling.Mip == MipFilter::None ? (linear_min ? SamplerFilter::Linear : SamplerFilter::Nearest) :
                sampling.Mip == MipFilter::Nearest           ? (linear_min ? SamplerFilter::LinearMipMapNearest : SamplerFilter::NearestMipMapNearest) :
                                                               (linear_min ? SamplerFilter::LinearMipMapLinear : SamplerFilter::NearestMipMapLinear);
            write_sampler({.MagFilter = sampling.MagFilter == TextureFilter::Linear ? SamplerFilter::Linear : SamplerFilter::Nearest, .MinFilter = min, .WrapS = sampling.WrapS, .WrapT = sampling.WrapT});
        }
        return sampler->second;
    };
    // Prefer the original texture, then any with matching image and sampling, then create one.
    // The glTF slot alone determines sRGB decoding.
    std::map<std::pair<state::Entity, uint16_t>, uint32_t> added_textures;
    const auto texture_of = [&](const ::TextureInfo &read, uint32_t source, bool srgb) -> uint32_t {
        const auto image = image_at_slot.find(read.Slot);
        if (image == image_at_slot.end()) return InvalidSlot;
        auto sampling = UnpackSampling(read.Sampling);
        sampling.Srgb = srgb;
        const auto holds = [&](uint32_t t) { return written_texture[t] != InvalidSlot && sa.Textures[t].Images.front() == image->second && SamplingOf(sa.Textures[t].Sampler ? &sa.Samplers[*sa.Textures[t].Sampler] : nullptr, srgb) == sampling; };
        if (source < sa.Textures.size() && holds(source)) return written_texture[source];
        for (uint32_t t = 0; t < sa.Textures.size(); ++t) {
            if (holds(t)) return written_texture[t];
        }
        const auto [added, adding] = added_textures.try_emplace({image->second, PackSampling(sampling)}, uint32_t(asset.textures.size()));
        if (!adding) return added->second;
        auto &texture = asset.textures.emplace_back();
        texture_sources.emplace_back();
        set_source(texture, image->second);
        texture.samplerIndex = sampler_of(sampling);
        return added->second;
    };

    std::vector<fastgltf::optional<size_t>> material_indices(material_count);
    asset.materials.reserve(material_count);
    bool uses_texture_transform = false;
    static const MaterialSourceMeta DefaultMeta{};
    std::vector<uint32_t> exported_ids;
    for (const auto &group : mesh_groups)
        for (const auto entity : group.Triangles) exported_ids.push_back(mesh_of(entity).GetStoreId());
    const auto uv_numbers = TexcoordNumbers(meshes, exported_ids);
    const auto uv_number = [&](std::string_view name) {
        const auto number = uv_numbers.find(name);
        return uint16_t(number != uv_numbers.end() ? number->second : UvSetIndex(name).value_or(0u));
    };
    // Index the names that textures read, followed by those of baked textures.
    auto uvs = TextureUvNames(r);
    for (const auto &baked : options.Baked)
        for (const auto *input : baked.Inputs)
            if (!std::ranges::contains(uvs, input->Uv)) uvs.push_back(input->Uv);
    using WrittenSlots = std::array<uint32_t, MTS_Count>;
    static constexpr auto NoWrittenSlots = [] { WrittenSlots slots; slots.fill(InvalidSlot); return slots; }();
    const auto material_of = [&](PBRMaterial pbr, const MaterialSourceMeta &meta, const WrittenSlots &written, std::string name) {
        // Preserve source extensions and emit new ones for nondefault values.
        auto bits = meta.ExtensionPresence;
        ForEachMaterialExtension([&](const auto &extension) {
            const std::remove_cvref_t<decltype(pbr.*extension.Ours)> defaults{};
            if (std::memcmp(&(pbr.*extension.Ours), &defaults, sizeof(defaults)) != 0) bits |= extension.Bit;
        });
        for (uint32_t s = 0; s < MTS_Count; ++s) {
            auto &read = MaterialTextureSlots[s].Get(pbr);
            read.Slot = written[s] != InvalidSlot ? written[s] : texture_of(read, meta.TextureSlots[s], MaterialTextureSlots[s].Srgb);
            read.TexCoord = uv_number(uvs[read.TexCoord]);
        }
        fastgltf::Material out{
            .pbrData = {
                .baseColorFactor = std::bit_cast<fastgltf::math::nvec4>(pbr.BaseColorFactor),
                .metallicFactor = pbr.MetallicFactor,
                .roughnessFactor = pbr.RoughnessFactor,
                .baseColorTexture = ToFgTexInfo(pbr.BaseColorTexture, &meta.BaseSlotMeta[0], uses_texture_transform),
                .metallicRoughnessTexture = ToFgTexInfo(pbr.RoughnessTexture.Texture, &meta.BaseSlotMeta[1], uses_texture_transform),
            },
            .normalTexture = ToFgScaledTexInfo<fastgltf::NormalTextureInfo>(pbr.NormalTexture, pbr.NormalScale.x, &meta.BaseSlotMeta[2], uses_texture_transform),
            .occlusionTexture = ToFgScaledTexInfo<fastgltf::OcclusionTextureInfo>(pbr.OcclusionTexture.Texture, pbr.OcclusionStrength, &meta.BaseSlotMeta[3], uses_texture_transform),
            .emissiveTexture = ToFgTexInfo(pbr.EmissiveTexture, &meta.BaseSlotMeta[4], uses_texture_transform),
            .emissiveFactor = std::bit_cast<fastgltf::math::nvec3>(pbr.EmissiveFactor),
            .alphaMode = FromAlphaMode(pbr.AlphaMode),
            .doubleSided = pbr.DoubleSided != 0u,
            .unlit = UnlitSurface(pbr),
            .alphaCutoff = pbr.AlphaCutoff,
            .name = std::move(name),
        };
        for (const auto &scalar : MaterialScalarExtensions) {
            if (bits & scalar.Bit || pbr.*scalar.Ours != scalar.Default) out.*scalar.Theirs = fastgltf::optional<fastgltf::num>{pbr.*scalar.Ours};
        }
        ForEachMaterialExtension([&](const auto &extension) {
            if (!(bits & extension.Bit)) return;
            auto &theirs = (out.*extension.Theirs).emplace();
            ForEachMaterialField(extension, [&](const auto &field) { WriteField(theirs, pbr.*extension.Ours, field, uses_texture_transform); });
        });
        return out;
    };
    // Compose glTF channels at the largest input size using the first input's coordinates and sampler.
    // Share matching channel layouts across materials.
    std::map<std::vector<std::tuple<uint32_t, uint32_t, uint32_t, bool, float>>, uint32_t> composed_textures;
    const auto repack = [&](PBRMaterial &pbr, MaterialSourceMeta &meta, WrittenSlots &written, std::string_view name) -> std::expected<void, std::string> {
        for (const auto &[slot, channels, turns] : RepackedSlots(pbr, exports_srgb)) {
            const auto &label = MaterialTextureSlots[slot].Label;
            const auto first = *std::ranges::find_if(channels, [](const auto &channel) { return channel.has_value(); });
            const auto coordinates = [](::TextureInfo t) {
                t.Slot = InvalidSlot;
                t.Sampling &= ~SamplingSrgb;
                return t;
            };
            std::vector<std::tuple<uint32_t, uint32_t, uint32_t, bool, float>> key;
            for (uint32_t c = 0; c < 4u; ++c) {
                if (!channels[c]) continue;
                key.emplace_back(c, channels[c]->Texture.Slot, channels[c]->Channel, bool(channels[c]->Texture.Sampling & SamplingSrgb), turns[c]);
                if (coordinates(channels[c]->Texture) != coordinates(first->Texture)) std::println(stderr, "Warning: material '{}' composes its glTF {} texture from textures with different texture coordinates, and the texture takes the first's.", name, label);
            }
            key.emplace_back(4u, first->Texture.Sampling & ~SamplingSrgb, 0u, MaterialTextureSlots[slot].Srgb, 1.f);
            const auto [texture, added] = composed_textures.try_emplace(std::move(key), uint32_t(asset.textures.size()));
            if (added) {
                std::map<uint32_t, std::variant<DecodedImage, DecodedImageF32>> images;
                uint32_t width = 0, height = 0;
                for (const auto &channel : channels) {
                    if (!channel || images.contains(channel->Texture.Slot)) continue;
                    const auto entity = image_at_slot.find(channel->Texture.Slot);
                    const auto keep = [&](auto &&decoded) {
                        if (!decoded) return false;
                        width = std::max(width, decoded->Width);
                        height = std::max(height, decoded->Height);
                        images.emplace(channel->Texture.Slot, std::move(*decoded));
                        return true;
                    };
                    std::vector<std::byte> storage;
                    const auto *image = entity != image_at_slot.end() ? &r.get<const Image>(entity->second) : nullptr;
                    const auto bytes = image ? EncodedImageBytes(r, *image, storage) : std::unexpected{std::string{}};
                    if (!bytes || !(floating.contains(channel->Texture.Slot) ? keep(DecodeImageRgba32f(*bytes, label)) : keep(DecodeImageRgba8(*bytes, label, image->Upright)))) {
                        return std::unexpected{std::format("Material '{}' reads an image that does not decode, so its glTF {} texture cannot be composed", name, label)};
                    }
                }
                // Convert color RGB channels to sRGB and all others to linear.
                std::vector<uint8_t> rgba(size_t(width) * height * 4u, 255u);
                for (uint32_t c = 0; c < 4u; ++c) {
                    if (!channels[c]) continue;
                    const bool from_srgb = !floating.contains(channels[c]->Texture.Slot) && (channels[c]->Texture.Sampling & SamplingSrgb) != 0u && channels[c]->Channel < 3u;
                    const bool to_srgb = MaterialTextureSlots[slot].Srgb && c < 3u;
                    std::visit([&]<typename Decoded>(const Decoded &image) {
                        for (uint32_t y = 0; y < height; ++y) {
                            for (uint32_t x = 0; x < width; ++x) {
                                const auto stored = image.Pixels[(size_t(y) * image.Height / height * image.Width + size_t(x) * image.Width / width) * 4u + channels[c]->Channel];
                                float value;
                                if constexpr (std::same_as<Decoded, DecodedImage>) value = std::to_integer<uint8_t>(stored) / 255.f;
                                else value = stored;
                                const bool kept = from_srgb == to_srgb && turns[c] == 1.f;
                                if (!kept) value = .5f + ((from_srgb ? SrgbToLinear(value) : value) - .5f) * turns[c];
                                rgba[(size_t(y) * width + x) * 4u + c] = ChannelByte(value, to_srgb && !kept);
                            }
                        }
                    },
                               images.at(channels[c]->Texture.Slot));
                }
                const auto image_name = std::format("{}_{}", name, label);
                auto png = EncodeImagePngRgba8(std::as_bytes(std::span{rgba}), width, height, image_name);
                if (!png) return std::unexpected{std::move(png.error())};
                const uint32_t bv = AddBufferView(*png);
                asset.images.emplace_back(fastgltf::Image{.data = fastgltf::sources::BufferView{.bufferViewIndex = bv, .mimeType = fastgltf::MimeType::PNG}, .name = image_name});
                image_extras.push_back(nullptr);
                asset.textures.emplace_back(fastgltf::Texture{
                    .samplerIndex = sampler_of(UnpackSampling(first->Texture.Sampling)),
                    .imageIndex = asset.images.size() - 1u,
                    .name = image_name,
                });
                texture_sources.emplace_back();
            }
            written[slot] = texture->second;
            MaterialTextureSlots[slot].Get(pbr) = first->Texture;
            if (slot < meta.BaseSlotMeta.size()) meta.BaseSlotMeta[slot] = {};
        }
        return {};
    };
    // Apply uniform overrides before converting units and scaling HDR texture factors.
    const auto rest_record = [&](uint32_t i, std::span<const graph::BakedInput *const> inputs = {}) {
        auto pbr = RestOf(r, material_entities[i], r.Resources.get<const MaterialRecords>().GetSpan<PBRMaterial>()[i]);
        for (const auto *input : inputs) {
            if (StorageOf(input->Input) != BakeStorage::Uniform) continue;
            VisitSurfaceValue(pbr, input->Input, [&]<class T>(T &field, auto *) {
                const auto &v = input->Texels;
                if constexpr (std::same_as<T, vec3>) field = {v[0], v[1], v[2]};
                else if constexpr (std::same_as<T, float>) field = v[0];
            });
        }
        return GltfModelOf(pbr).Record;
    };
    const auto meta_of = [&](state::Entity entity) -> const MaterialSourceMeta & {
        const auto *source_meta = r.try_get<const MaterialSourceMeta>(entity);
        return source_meta ? *source_meta : DefaultMeta;
    };
    // Retain original materials for unbaked primitives and variant bindings.
    const auto &arenas = meshes.Arenas();
    std::vector<bool> exported(material_count, true);
    std::map<std::pair<state::Entity, uint32_t>, size_t> baked_indices;
    for (const auto &baked : options.Baked) {
        const auto index = r.get<const Material>(baked.Material).Index;
        exported[index] = false;
        baked_indices.try_emplace({baked.Mesh, index});
    }
    for (const auto &group : mesh_groups) {
        for (const auto entity : group.Triangles) {
            for (const auto index : arenas.PrimitiveMaterials.Get(meshes.Get(mesh_of(entity).GetStoreId()).PrimitiveMaterials)) {
                if (index < material_count && !exported[index] && !baked_indices.contains({entity, index})) exported[index] = true;
            }
            if (const auto *variant_mappings = r.try_get<const MaterialVariantMappings>(entity)) {
                for (const auto &mappings : variant_mappings->Mappings) {
                    for (const auto &m : mappings) {
                        if (m) exported[MaterialIndexOf(r, *m)] = true;
                    }
                }
            }
        }
        for (const auto *entities : {&group.Lines, &group.Points}) {
            for (const auto entity : *entities) {
                for (const auto index : arenas.PrimitiveMaterials.Get(meshes.Get(mesh_of(entity).GetStoreId()).PrimitiveMaterials)) {
                    if (index < material_count) exported[index] = true;
                }
            }
        }
    }
    for (uint32_t i = 1; i < material_count; ++i) {
        const auto entity = material_entities[i];
        if (entity == state::Null) continue;
        const auto &meta = meta_of(entity);
        if (meta.ImplicitDefault || !exported[i]) continue;
        auto pbr = rest_record(i);
        auto packed_meta = meta;
        auto written = NoWrittenSlots;
        if (auto repacked = repack(pbr, packed_meta, written, r.get<const Material>(entity).Name); !repacked) return std::unexpected{std::move(repacked.error())};
        material_indices[i] = asset.materials.size();
        asset.materials.emplace_back(material_of(pbr, packed_meta, written, meta.NameWasEmpty ? std::string{} : r.get<const Material>(entity).Name));
    }
    // Deduplicate mesh-specific material copies and textures by baked inputs.
    std::map<graph::BakedInputs, size_t> baked_materials;
    std::map<graph::BakedInputs, uint32_t> baked_textures;
    for (const auto &baked : options.Baked) {
        const auto index = r.get<const Material>(baked.Material).Index;
        const auto &inputs = baked.Inputs;
        const auto [exported, added] = baked_materials.try_emplace(inputs, asset.materials.size());
        baked_indices.at({baked.Mesh, index}) = exported->second;
        if (!added) continue;
        auto pbr = rest_record(index, inputs);
        auto meta = meta_of(baked.Material);
        auto written = NoWrittenSlots;
        const auto &name = r.get<const Material>(baked.Material).Name;
        if (auto repacked = repack(pbr, meta, written, name); !repacked) return std::unexpected{std::move(repacked.error())};
        // Name mesh-independent results after the bake and others after the mesh.
        const auto suffix_of = [&](std::span<const graph::BakedInput *const> of) {
            return std::ranges::all_of(of, [](const graph::BakedInput *input) { return input->Mesh == state::Null; }) ? std::string{"baked"} : GetName(r, baked.Mesh);
        };
        const auto images = PackBaked(baked, pbr, meta);
        const auto name_of = [&](size_t i) { return std::format("{}_{}_{}", name, suffix_of(images[i].second.Inputs), MaterialTextureSlots[images[i].first].Label); };
        std::vector<std::expected<std::vector<std::byte>, std::string>> pngs(images.size());
        ParallelFor(uint32_t(images.size()), [&](uint32_t i) {
            const auto &image = images[i].second;
            if (!baked_textures.contains(image.Inputs)) pngs[i] = EncodeImagePngRgba8(std::as_bytes(std::span{image.Rgba}), image.Width, image.Height, name_of(i));
        });
        for (size_t i = 0; i < images.size(); ++i) {
            const auto &[slot, image] = images[i];
            const auto [texture, packed] = baked_textures.try_emplace(image.Inputs, uint32_t(asset.textures.size()));
            if (packed) {
                const auto image_name = name_of(i);
                if (!pngs[i]) return std::unexpected{std::move(pngs[i].error())};
                const uint32_t bv = AddBufferView(*pngs[i]);
                asset.images.emplace_back(fastgltf::Image{.data = fastgltf::sources::BufferView{.bufferViewIndex = bv, .mimeType = fastgltf::MimeType::PNG}, .name = image_name});
                image_extras.push_back(nullptr);
                asset.textures.emplace_back(fastgltf::Texture{.imageIndex = asset.images.size() - 1u, .name = image_name});
                texture_sources.emplace_back();
            }
            written[slot] = texture->second;
            MaterialTextureSlots[slot].Get(pbr) = {.TexCoord = uint16_t(std::ranges::find(uvs, image.Inputs.front()->Uv) - uvs.begin())};
            if (slot < meta.BaseSlotMeta.size()) meta.BaseSlotMeta[slot] = {};
        }
        asset.materials.emplace_back(material_of(pbr, meta, written, std::format("{}_{}", name, suffix_of(inputs))));
    }

    TransformExport transforms{nodes.size()};
    bool uses_animation_pointer = false;
    {
        const auto *animations = r.try_get<const Animations>(state::Document);
        const auto animation_names = animations ? std::span<const std::string>{animations->Names} : std::span<const std::string>{};
        asset.animations.reserve(animation_names.size());
        for (const auto &name : animation_names) asset.animations.emplace_back(fastgltf::Animation{.name = name});
        std::vector<float> times;
        const auto &range = r.get<const TimelineRange>(state::Document);
        const auto duration = (range.EndFrame - 1.) / range.Fps;
        const TransformExport::Write push_channel = [&](size_t animation, fastgltf::AnimationChannel target, const AnimationChannel &channel) {
            times.assign_range(channel.Times);
            const uint32_t t_acc = AddDataAccessor(std::span<const float>{times});
            accessors[t_acc].min = MakeBounds({double(times.front())});
            accessors[t_acc].max = MakeBounds({double(times.back())});
            // Weights channels pack every target into scalar elements, and bool channels are unsigned bytes.
            const auto width = channel.Target.Component == state::Key<MorphWeightRange>() ? 1 : channel.Target.Count;
            using enum fastgltf::AccessorType;
            constexpr std::array types{Scalar, Vec2, Vec3, Vec4};
            const auto values = [&](auto &data, fastgltf::ComponentType type) {
                return AddAccessor(std::as_bytes(std::span{data}), {.count = data.size() / width, .type = types[width - 1], .componentType = type});
            };
            uint32_t v_acc;
            if (channel.Target.Kind == ValueKind::Bool) {
                std::vector<uint8_t> flags;
                flags.reserve(channel.Values().size());
                for (auto v : channel.Values()) flags.push_back(v != 0.f);
                v_acc = values(flags, fastgltf::ComponentType::UnsignedByte);
            } else v_acc = values(channel.Values(), fastgltf::ComponentType::Float);
            auto &anim = asset.animations[animation];
            anim.samplers.emplace_back(fastgltf::AnimationSampler{.inputAccessor = t_acc, .outputAccessor = v_acc, .interpolation = channel.Target.Held() ? fastgltf::AnimationInterpolation::Step : FromInterp(channel.Interp)});
            target.samplerIndex = anim.samplers.size() - 1;
            anim.channels.emplace_back(std::move(target));
        };
        for (size_t i = 0; i < nodes.size(); ++i) {
            nodes[i].Root = i;
            const auto e = nodes[i].Entity;
            if (e == state::Null || nodes[i].Placed || r.all_of<ArmatureModifier>(e)) continue;
            if (auto *s = r.try_get<const TransformStack>(e)) {
                nodes[i].Root = transforms.Add(i, r.get<const Transform>(e), *s, r.try_get<const AnimationClips>(e), range.Fps, duration, push_channel);
            }
        }
        const auto pointer_channel = [](const gltf::PointerRow &row, size_t index, size_t element = 0) {
            return fastgltf::AnimationChannel{.samplerIndex = 0, .path = fastgltf::AnimationPath::Pointer, .pointer = std::vformat(row.Template, std::make_format_args(index, element))};
        };
        for (const auto entity : SortedEntities(r.view<const AnimationClips>())) {
            const auto camera = camera_entity_to_index.find(entity), lamp = light_entity_to_index.find(entity);
            const auto optics = camera == camera_entity_to_index.end() ? CameraOptics{} : RestOf<CameraOptics>(r, entity);
            const auto light = lamp == light_entity_to_index.end() ? SceneLight{} : RestOf<SceneLight>(r, entity);
            for (auto clip : r.get<const AnimationClips>(entity).Clips) {
                if (clip.Animation >= animation_names.size()) continue;
                if (r.all_of<MorphWeightRange, ObjectGeometry>(entity)) PackWeights(r, entity, clip);
                // Sample a derived glTF property at the union of its inputs' keys.
                std::vector<ChannelTarget> converted;
                const auto convert = [&](const auto &base, uint32_t index, ChannelTarget target, auto evaluate, auto... inputs) {
                    const std::array drivers{clip.Find(target), clip.Find(inputs)...};
                    std::vector<float> keys;
                    for (auto *ch : drivers)
                        if (ch) animation::AppendTimes(keys, *ch);
                    if (keys.empty()) return;
                    const auto sample = [&](float t) {
                        auto value = base;
                        for (auto *ch : drivers)
                            if (ch) animation::ApplyChannel(value, *ch, t);
                        return evaluate(value);
                    };
                    AnimationChannel out{.Target = target};
                    animation::Refine(keys, sample, [&](float t, auto v) {
                        out.Times.push_back(t);
                        if constexpr (std::same_as<decltype(v), float>) out.Values().push_back(v);
                        else
                            for (uint32_t i = 0; i < target.Count; ++i) out.Values().push_back(v[i]);
                    });
                    converted.push_back(target);
                    uses_animation_pointer = true;
                    push_channel(clip.Animation, pointer_channel(*gltf::RowOf(target, optics.Parallel), index), out);
                };
                using animation::Target;
                if (camera != camera_entity_to_index.end()) {
                    using C = CameraOptics;
                    const auto lens = Target<&C::Lens>(), height = Target<&C::HalfHeight>(), width = Target<&C::Horizontal>();
                    if (!optics.Angular && !optics.Parallel) {
                        convert(optics, camera->second, lens, [](auto &v) { return v.Angle(); }, height);
                        if (optics.Horizontal) convert(optics, camera->second, width, [](auto &v) { return v.Horizontal / v.HalfHeight; }, height);
                        else converted.push_back(width);
                    } else if (optics.Angular && optics.Parallel) {
                        convert(optics, camera->second, width, [](auto &v) { return v.HalfWidth(); }, height);
                    }
                    if (clip.Find(Target<&C::Parallel>())) std::println(stderr, "Warning: glTF uses the default projection of '{}' throughout the animation.", GetName(r, entity));
                    if (optics.Angular == bool(optics.Parallel) && (clip.Find(lens) || clip.Find(width) || clip.Find(height)))
                        std::println(stderr, "Warning: sampled camera framing on '{}' for glTF.", GetName(r, entity));
                }
                if (lamp != light_entity_to_index.end()) {
                    using L = SceneLight;
                    const auto index = lamp->second;
                    const auto intensity = Target<&L::Intensity>(), exposure = Target<&L::Exposure>(), radius = Target<&L::Radius>(),
                               diameter = Target<&L::AngularDiameter>(), ideal = Target<&L::Ideal>(), norm = Target<&L::Normalize>(),
                               color = Target<&L::Color>(), temperature = Target<&L::Temperature>(), kelvin = Target<&L::UseTemperature>(),
                               outer = Target<&L::OuterConeAngle>(), inner = Target<&L::InnerConeAngle>(), softness = Target<&L::Softness>(), smooth = Target<&L::SmoothCone>();
                    const auto scale = light_scales[index];
                    const auto negative = [&](ChannelTarget target) {
                        const auto *ch = clip.Find(target);
                        if (!ch) return false;
                        if (ch->Curve()) return true;
                        for (size_t i = 0; i < ch->Times.size(); ++i)
                            for (float v : std::span{ch->Values()}.subspan(ch->ValueOffset(i), target.Count))
                                if (v < 0) return true;
                        return false;
                    };
                    if (scale != 1 || light.UseTemperature || clip.Find(kelvin) || negative(color))
                        convert(light, index, color, [scale](const L &l) { return Clamp(l.Tint() / scale, 0.f, 1.f); }, temperature, kelvin);
                    if (scale != 1 || light.Exposure || light.Radius || light.AngularDiameter || clip.Find(exposure) || clip.Find(radius) || clip.Find(diameter) || clip.Find(ideal) || clip.Find(norm) || negative(intensity))
                        convert(light, index, intensity, [scale](const L &l) { return PunctualIntensity(l) * scale; }, exposure, diameter, radius, ideal, norm);
                    if (light.Type == LightType::Spot && (light.SmoothCone || clip.Find(smooth) || light.OuterConeAngle > std::numbers::pi_v<float> / 2)) {
                        convert(light, index, inner, SpotInner, outer, smooth, softness);
                        convert(light, index, outer, SpotAngle);
                    }
                }
                for (const auto &input : clip.Channels) {
                    if (std::ranges::contains(converted, input.Target)) continue;
                    if (StackChannel(input.Target) || input.Times.empty() || input.Target.Count == 0) continue;
                    const auto *row = gltf::RowOf(input.Target, optics.Parallel);
                    if (!row) continue;
                    // In-between weights also need samples before splitting the track into layers.
                    AnimationChannel sampled;
                    const auto &source = input.Curve() ? (sampled = animation::LinearCurve<float>(input, duration)) : input;
                    std::optional<AnimationChannel> bone;
                    std::optional<fastgltf::AnimationChannel> target;
                    switch (row->Space) {
                        case gltf::PointerSpace::Node: {
                            const auto it = node_index_of.find(entity);
                            if (it == node_index_of.end()) break;
                            const auto node = it->second;
                            if (source.Target.Component == state::Key<BoneDelta>()) {
                                const auto arm_obj = FindArmatureObject(r, entity);
                                const auto *arm = arm_obj != state::Null ? r.try_get<const Armature>(r.get<const ArmatureObject>(arm_obj).Entity) : nullptr;
                                const auto index = r.get<const BoneIndex>(entity).Index;
                                if (!arm || index >= arm->Bones.size()) break;
                                ConvertBoneChannel(bone.emplace(source), arm->Bones[index].RestLocal, false);
                            }
                            if (source.Target.Component == state::Key<MorphWeightRange>()) {
                                const auto &mesh = RecordOf(r, r.get<const ObjectGeometry>(entity).Entity);
                                const auto first = source.Target.Offset / sizeof(float);
                                if (first + source.Target.Count > mesh.Shapes.size()) continue;
                                if (source.Target.Count == mesh.Shapes.size()) {
                                    target = fastgltf::AnimationChannel{.samplerIndex = 0, .nodeIndex = node, .path = fastgltf::AnimationPath::Weights};
                                    if (mesh.MorphTargetCount == mesh.Shapes.size()) break;
                                    push_channel(clip.Animation, std::move(*target), LayerTrack(mesh.Shapes, mesh.MorphTargetCount, source));
                                } else {
                                    const auto &shape = mesh.Shapes[first];
                                    if (shape.Inbetweens.empty()) {
                                        target = pointer_channel(*row, node, shape.Primary.Layer);
                                        break;
                                    }
                                    // Evaluate just this family, then address its layers in the exported mesh.
                                    auto local = shape;
                                    uint32_t n = 0;
                                    local.EachLayer([&](auto &l) { l.Layer = n++; });
                                    const auto track = LayerTrack({&local, 1}, n, source);
                                    uses_animation_pointer = true;
                                    n = 0;
                                    shape.EachLayer([&](const auto &l) { push_channel(clip.Animation, pointer_channel(*row, node, l.Layer), WeightComponent(track, n++)); });
                                }
                                continue;
                            }
                            if (source.Target.Component == state::Key<Visibility>()) {
                                nodes[node].AnimatedVisibility = true;
                                target = pointer_channel(*row, node);
                            } else target = fastgltf::AnimationChannel{.samplerIndex = 0, .nodeIndex = node, .path = gltf::NodePath(*row)};
                            break;
                        }
                        case gltf::PointerSpace::Material:
                            if (const auto *material = r.try_get<const Material>(entity); material && material_indices[material->Index]) target = pointer_channel(*row, *material_indices[material->Index]);
                            break;
                        case gltf::PointerSpace::Camera:
                            if (camera != camera_entity_to_index.end()) target = pointer_channel(*row, camera->second);
                            break;
                        case gltf::PointerSpace::Light:
                            if (lamp == light_entity_to_index.end()) break;
                            // A type change can leave keys on fields absent from the exported light.
                            if (light.Type == LightType::Directional && source.Target == Target<&SceneLight::Range>()) continue;
                            if (light.Type != LightType::Spot && (source.Target == Target<&SceneLight::InnerConeAngle>() || source.Target == Target<&SceneLight::OuterConeAngle>())) continue;
                            target = pointer_channel(*row, lamp->second);
                            break;
                        case gltf::PointerSpace::ImageLight:
                            if (const auto it = std::ranges::find(image_light_scenes, entity); it != image_light_scenes.end()) target = pointer_channel(*row, size_t(it - image_light_scenes.begin()));
                            break;
                    }
                    if (!target) continue;
                    uses_animation_pointer |= target->path == fastgltf::AnimationPath::Pointer;
                    push_channel(clip.Animation, std::move(*target), bone ? *bone : source);
                }
            }
        }
        std::erase_if(asset.animations, [](const auto &animation) { return animation.channels.empty(); });
    }

    asset.meshes.reserve(mesh_groups.size());
    std::vector<std::vector<std::string>> target_names;

    // Batch GPU reads to keep submission count independent of mesh count.
    std::unordered_map<state::Entity, uint32_t> read_of;
    std::vector<uint32_t> triangle_ids, loose_ids;
    std::vector<std::vector<uint32_t>> triangle_faces, loose_edges, loose_vertices;
    for (const auto &group : mesh_groups) {
        for (const auto entity : group.Triangles) {
            read_of.emplace(entity, uint32_t(triangle_ids.size()));
            const auto mesh = mesh_of(entity);
            triangle_ids.push_back(mesh.GetStoreId());
            triangle_faces.push_back(HandleList(mesh.faces()));
        }
        for (const auto *entities : {&group.Lines, &group.Points}) {
            for (const auto entity : *entities) {
                read_of.emplace(entity, uint32_t(loose_ids.size()));
                const auto mesh = mesh_of(entity);
                loose_ids.push_back(mesh.GetStoreId());
                loose_edges.push_back(HandleList(mesh.edges()));
                loose_vertices.push_back(meshes.Get(mesh.GetStoreId()).HasAuthoredNormals ? HandleList(mesh.vertices()) : std::vector<uint32_t>{});
            }
        }
    }
    const auto records_of = [](std::span<const uint32_t> ids, std::span<const std::vector<uint32_t>> elements) {
        std::vector<RecordElements> records;
        records.reserve(ids.size());
        for (uint32_t i = 0u; i < ids.size(); ++i) records.push_back({ids[i], elements[i]});
        return records;
    };
    const auto face_records = records_of(triangle_ids, triangle_faces);
    const auto face_valences = FaceValences(meshes, pipelines, face_records);
    const auto triangle_vertices = OrdinalTriangles(meshes, pipelines, triangle_ids);
    const auto loose_positions = OrdinalPositions(meshes, pipelines, loose_ids);
    const auto loose_ends = EdgeEndpoints(meshes, pipelines, records_of(loose_ids, loose_edges));
    const auto loose_normals = VertexNormals(meshes, pipelines, records_of(loose_ids, loose_vertices));

    const auto emit_non_triangle_attrs = [&](std::vector<fastgltf::Attribute> &out, const Mesh &mesh, std::span<const vec3> normals) {
        const auto store_id = mesh.GetStoreId();
        const auto &record = meshes.Get(store_id);
        if (record.HasAuthoredNormals) {
            out.emplace_back(fastgltf::Attribute{"NORMAL", AddDataAccessor(normals, fastgltf::BufferTarget::ArrayBuffer)});
        }
        const auto color = written_attribute(store_id, ColorName, AttributeType::Vec3, false), opacity = written_attribute(store_id, OpacityName, AttributeType::Float, false);
        if (color != InvalidOffset || opacity != InvalidOffset) EmitColor(out, color, opacity, mesh.vertices(), [](uint32_t, Mesh::VH v) { return *v; });
    };
    bool uses_gaussian_splatting = false;
    // The opacity and the first harmonic are required, and a cloud can lack them.
    const auto emit_splat_attrs = [&](std::vector<fastgltf::Attribute> &out, const Mesh &mesh) {
        const auto store_id = mesh.GetStoreId();
        const auto emit = [&]<typename T>(std::string name, std::string_view held, T missing) {
            const auto values = meshes.VertexAttribute<T>(store_id, held);
            std::vector<T> splats;
            splats.reserve(mesh.VertexCount());
            for (const auto v : mesh.vertices()) splats.push_back(values.GetOr(*v, missing));
            out.emplace_back(fastgltf::Attribute{std::move(name), AddDataAccessor(std::span<const T>{splats}, fastgltf::BufferTarget::ArrayBuffer)});
        };
        emit(std::string{SplatRotation}, RotationName, vec4{});
        emit(std::string{SplatScale}, ScaleName, vec3{});
        emit(std::string{SplatOpacity}, OpacityName, 1.f);
        for (uint32_t k = 0; k < std::max(meshes.Splats(store_id).HarmonicCount, 1u); ++k) emit(SplatHarmonic(k), HarmonicName(k), vec3{});
    };
    for (const auto &group : mesh_groups) {
        fastgltf::small_vector<fastgltf::Primitive, 1> primitives;
        std::vector<fastgltf::num> default_weights;
        auto &names = target_names.emplace_back();
        const auto push_prim = [&](fastgltf::PrimitiveType type, auto &&attrs, const fastgltf::optional<size_t> &indices = {}, const fastgltf::optional<size_t> &material = {}) {
            primitives.emplace_back(fastgltf::Primitive{.attributes = std::forward<decltype(attrs)>(attrs), .type = type, .indicesAccessor = indices, .materialIndex = material});
        };

        for (const auto entity : group.Triangles) {
            const auto &mesh = mesh_of(entity);
            const auto store_id = mesh.GetStoreId();
            const auto &record = meshes.Get(store_id);
            const auto total_vcount = mesh.VertexCount();
            const auto vertices = mesh.VertexValues();
            std::vector<uint32_t> vertex_handles;
            arenas.Vertices.ForEach(record.Vertices, [&](ElementHandle handle, uint32_t) { vertex_handles.push_back(handle.Value); });
            const auto primitive_materials = arenas.PrimitiveMaterials.Get(record.PrimitiveMaterials);
            const auto corner_normals = meshes.GetCornerNormals(mesh);
            const auto triangle_corners = meshes.GetTriangleCorners(store_id);
            const auto tangent = written_attribute(store_id, TangentName, AttributeType::Vec4, true);
            const auto color = written_attribute(store_id, ColorName, AttributeType::Vec3, true), opacity = written_attribute(store_id, OpacityName, AttributeType::Float, true);
            struct UvSet {
                uint32_t Number;
                NamedAttributeView<vec2> Values;
                vec2 At(uint32_t corner) const { return {Values[corner].x, 1.f - Values[corner].y}; }
            };
            std::vector<UvSet> uv_sets;
            meshes.ForEachNamedAttribute(store_id, [&](uint32_t attribute, const NamedAttribute &entry) {
                if (ExportsAsTexcoord(entry)) uv_sets.push_back({uv_number(entry.NameView()), meshes.AttributeView<vec2>(attribute)});
            });
            std::ranges::sort(uv_sets, {}, &UvSet::Number);
            const auto *layout_ptr = r.try_get<const MeshSourceLayout>(entity);
            const MeshSourceLayout synthesized_layout{.AttributeFlags = {MeshAttributeBit_Normal}, .HasSourceIndices = {1}};
            const auto &layout = layout_ptr ? *layout_ptr : synthesized_layout;
            const auto *variant_mappings = r.try_get<const MaterialVariantMappings>(entity);
            const auto prim_count = layout.AttributeFlags.size();

            struct CornerRef {
                uint32_t Vertex, Corner;
            };
            const auto custom = ExportedAttributes(meshes, store_id, true);
            // The vertex ordinal already distinguishes all vertex-domain values in the weld key.
            const auto corner_custom = custom | std::views::filter([&](uint32_t attribute) { return meshes.GetAttribute(attribute).Domain == AttributeDomain::Corner; }) | std::ranges::to<std::vector>();
            const auto read = read_of.at(entity);
            // Preserve stored triangle shading and derive any missing shading from authored normals.
            const auto &connectivity = mesh.GetConnectivity();
            const auto handle_of = [&](uint32_t attribute, const CornerRef &ref) {
                const auto domain = meshes.GetAttribute(attribute).Domain;
                const auto corner = triangle_corners[ref.Corner];
                return domain == AttributeDomain::Vertex ? vertex_handles[ref.Vertex] : domain == AttributeDomain::Face ? *connectivity.FaceOf(he::HH{corner}) :
                                                                                                                          corner;
            };
            const auto *authored = r.try_get<const AuthoredCornerNormals>(entity);
            const bool pending = authored && authored->Corners.size() == mesh.HalfEdgeCount() && graph::NodesOf(r, entity).size() == 1u;
            const bool held = !pending && std::ranges::all_of(face_valences[read], [](uint32_t valence) { return valence == 3u; });
            // Preserve pending custom normals until base normals are available.
            const auto held_offsets = authored ? std::span<const vec2>{authored->Offsets} : std::span<const vec2>{};
            const auto offsets = meshes.CustomNormals(store_id);
            const bool with_offsets = held && (!held_offsets.empty() || !offsets.empty());
            const auto sharp_faces = meshes.SharpFaces(store_id), sharp_edges = meshes.SharpEdges(store_id);
            const auto sharpness_of = [&](const CornerRef &ref) {
                const he::HH h{triangle_corners[ref.Corner]};
                return vec2{float(sharp_faces.GetOr(*connectivity.FaceOf(h))), float(sharp_edges.GetOr(*connectivity.Edge(h)))};
            };
            const auto offset_of = [&](const CornerRef &ref) {
                const auto h = triangle_corners[ref.Corner];
                return held_offsets.empty() ? offsets[h] : held_offsets[h];
            };
            std::vector<std::vector<CornerRef>> corners_per_prim(prim_count);
            const auto &faces = triangle_faces[read];
            const auto first_triangles = meshes.GetHandleValues(store_id, MeshStore::ElementDomain::Face, arenas.FaceTriangles);
            const auto face_primitives = meshes.FacePrimitives(store_id);
            const auto &corner_vertices = triangle_vertices[read];
            for (uint32_t f = 0u; f < faces.size(); ++f) {
                const auto first = arenas.Triangles.Ordinal(record.TriangleData, ElementHandle{first_triangles[faces[f]]}) * 3u;
                const auto count = (face_valences[read][f] - 2u) * 3u;
                if (const uint32_t p = face_primitives.GetOr(faces[f]); p < prim_count) {
                    auto &out = corners_per_prim[p];
                    for (uint32_t k = 0; k < count; ++k) out.emplace_back(corner_vertices[first + k], first + k);
                }
            }

            const uint32_t skin_groups = total_vcount > 0 ? record.StoredSkinGroups() : 0u;
            const uint32_t target_count = total_vcount > 0 ? record.StoredTargets() : 0u;
            // A nonzero delta implies source data because CreateMesh zero-fills missing normal deltas.
            bool has_normal_deltas = false;
            for (uint32_t t = 0; t < target_count && !has_normal_deltas; ++t) {
                for (uint32_t i = 0; i < total_vcount && !has_normal_deltas; ++i) {
                    has_normal_deltas = arenas.Morph.Get(record.Morph, vertex_handles[i], t, target_count).NormalDelta != vec3{0};
                }
            }
            const bool has_tangent_deltas = !layout.MorphTangentDeltas.empty() && layout.MorphTangentDeltas.size() == size_t(total_vcount) * target_count;

            uint32_t any_flags = 0;
            for (const auto f : layout.AttributeFlags) any_flags |= f;

            for (uint32_t prim_idx = 0; prim_idx < prim_count; ++prim_idx) {
                auto &prim_corners = corners_per_prim[prim_idx];
                if (prim_corners.empty()) continue;
                const auto flags = layout.AttributeFlags[prim_idx];
                const bool emit_normal = (flags & MeshAttributeBit_Normal) && !corner_normals.empty();
                // Omit an attribute that only this primitive's source lacked until an edit gives it values here.
                const auto emits = [&](uint32_t bit, auto &&edited) { return !(any_flags & ~flags & bit) || std::ranges::any_of(prim_corners, edited); };
                std::vector<UvSet> emitted_uvs;
                std::ranges::copy_if(uv_sets, std::back_inserter(emitted_uvs), [&](const UvSet &uv) {
                    return emits(TexcoordBit(uv.Number), [&](const CornerRef &c) { return uv.At(triangle_corners[c.Corner]) != vec2{0}; });
                });
                const auto emits_named = [&](uint32_t attribute, uint32_t bit) {
                    if (attribute == InvalidOffset) return false;
                    const auto &entry = meshes.GetAttribute(attribute);
                    const auto missing = std::bit_cast<std::array<float, 4>>(MissingValue(entry.NameView()));
                    return emits(bit, [&](const CornerRef &c) {
                        const auto value = AttributeFloats(meshes, attribute, handle_of(attribute, c));
                        return !std::ranges::equal(value | std::views::take(AttributeComponents(entry.Type)), missing | std::views::take(AttributeComponents(entry.Type)));
                    });
                };
                const bool emit_tangent = emits_named(tangent, MeshAttributeBit_Tangent);
                // glTF multiplies every material by COLOR_0, so omit colors that a material ignores.
                const auto &material = GetMaterials(r)[prim_idx < primitive_materials.size() ? primitive_materials[prim_idx] : 0u];
                const auto prim_color = material.MeshColor ? color : InvalidOffset, prim_opacity = material.MeshOpacity ? opacity : InvalidOffset;
                const bool emit_color = emits_named(prim_color, MeshAttributeBit_Color0) || emits_named(prim_opacity, MeshAttributeBit_Color0);
                auto keyed = corner_custom;
                for (const auto [attribute, emitted] : {std::pair{tangent, emit_tangent}, {prim_color, emit_color}, {prim_opacity, emit_color}}) {
                    if (emitted && attribute != InvalidOffset && meshes.GetAttribute(attribute).Domain != AttributeDomain::Vertex) keyed.push_back(attribute);
                }

                const bool emit_indices = prim_idx < layout.HasSourceIndices.size() ? layout.HasSourceIndices[prim_idx] != 0 : true;
                std::vector<CornerRef> export_refs;
                std::vector<uint32_t> indices;
                if (emit_indices) {
                    uint32_t stride = sizeof(uint32_t) + (emit_normal ? sizeof(vec3) : 0u);
                    stride += uint32_t(emitted_uvs.size() * sizeof(vec2) + keyed.size() * sizeof(std::array<float, 4>)) + (held ? sizeof(vec2) : 0u) + (with_offsets ? sizeof(vec2) : 0u);
                    std::vector<std::byte> keys(prim_corners.size() * size_t(stride));
                    for (size_t i = 0; i < prim_corners.size(); ++i) {
                        auto *dst = keys.data() + i * stride;
                        const auto append = [&dst](const auto &v) {
                            std::memcpy(dst, &v, sizeof(v));
                            dst += sizeof(v);
                        };
                        const auto &c = prim_corners[i];
                        append(c.Vertex);
                        if (emit_normal) append(corner_normals[c.Corner]);
                        for (const auto &uv : emitted_uvs) append(uv.At(triangle_corners[c.Corner]));
                        for (const auto attribute : keyed) append(AttributeFloats(meshes, attribute, handle_of(attribute, c)));
                        if (held) append(sharpness_of(c));
                        if (with_offsets) append(offset_of(c));
                    }
                    export_refs.reserve(prim_corners.size());
                    indices.reserve(prim_corners.size());
                    std::unordered_map<std::string_view, uint32_t> dot_index;
                    dot_index.reserve(prim_corners.size());
                    const auto key_of = [&](size_t i) { return std::string_view{reinterpret_cast<const char *>(keys.data() + i * stride), stride}; };
                    // Preserve mesh vertex order through welding on reload.
                    auto by_vertex = std::views::iota(size_t{0}, prim_corners.size()) | std::ranges::to<std::vector>();
                    std::ranges::stable_sort(by_vertex, {}, [&](size_t i) { return prim_corners[i].Vertex; });
                    for (const auto i : by_vertex) {
                        if (dot_index.try_emplace(key_of(i), uint32_t(export_refs.size())).second) export_refs.emplace_back(prim_corners[i]);
                    }
                    for (size_t i = 0; i < prim_corners.size(); ++i) indices.emplace_back(dot_index.at(key_of(i)));
                } else {
                    export_refs = std::move(prim_corners);
                }
                const uint32_t export_count = export_refs.size();

                std::vector<vec3> positions(export_count);
                for (uint32_t i = 0; i < export_count; ++i) {
                    positions[i] = vertices[vertex_handles[export_refs[i].Vertex]].Position;
                }
                std::vector<fastgltf::Attribute> prim_attrs;
                prim_attrs.emplace_back(fastgltf::Attribute{"POSITION", AddPositionAccessor(positions)});

                const auto emit = [&](std::string_view name, auto &&value_of) {
                    const auto values = export_refs | std::views::transform(value_of) | std::ranges::to<std::vector>();
                    prim_attrs.emplace_back(fastgltf::Attribute{std::string{name}, AddDataAccessor(std::span{values}, fastgltf::BufferTarget::ArrayBuffer)});
                };
                if (emit_normal) emit("NORMAL", [&](const CornerRef &ref) { return corner_normals[ref.Corner]; });
                if (emit_tangent) emit("TANGENT", [&](const CornerRef &ref) { return std::bit_cast<vec4>(AttributeFloats(meshes, tangent, handle_of(tangent, ref))); });
                if (emit_color) EmitColor(prim_attrs, prim_color, prim_opacity, export_refs, handle_of);
                for (const auto &uv : emitted_uvs) emit(std::format("TEXCOORD_{}", uv.Number), [&](const CornerRef &ref) { return uv.At(triangle_corners[ref.Corner]); });
                for (const auto attribute : custom) EmitCustom(prim_attrs, attribute, export_refs, [&](const CornerRef &ref) { return handle_of(attribute, ref); });
                if (held) emit(HeldSharpnessAttribute, sharpness_of);
                if (with_offsets) emit(HeldNormalOffsetAttribute, offset_of);

                // Each group of four influences is one JOINTS and WEIGHTS set.
                for (uint32_t g = 0; g < skin_groups; ++g) {
                    const auto skin = [&](uint32_t i) { return arenas.Skin.Get(record.Skin, vertex_handles[export_refs[i].Vertex], g, skin_groups); };
                    std::vector<std::array<uint16_t, 4>> joints(export_count);
                    for (uint32_t i = 0; i < export_count; ++i) {
                        const auto j = skin(i).Joints;
                        joints[i] = {uint16_t(j.x), uint16_t(j.y), uint16_t(j.z), uint16_t(j.w)};
                    }
                    const auto joint_accessor = AddAccessor(std::as_bytes(std::span{joints}), {.count = joints.size(), .type = fastgltf::AccessorType::Vec4, .componentType = fastgltf::ComponentType::UnsignedShort}, fastgltf::BufferTarget::ArrayBuffer);
                    prim_attrs.emplace_back(fastgltf::Attribute{std::format("JOINTS_{}", g), joint_accessor});
                    std::vector<vec4> weights(export_count);
                    for (uint32_t i = 0; i < export_count; ++i) weights[i] = skin(i).Weights;
                    prim_attrs.emplace_back(fastgltf::Attribute{std::format("WEIGHTS_{}", g), AddDataAccessor(std::span<const vec4>(weights), fastgltf::BufferTarget::ArrayBuffer)});
                }

                std::vector<std::vector<fastgltf::Attribute>> prim_targets;
                if (target_count > 0) {
                    prim_targets.reserve(target_count);
                    std::vector<vec3> deltas(export_count);
                    for (uint32_t t = 0; t < target_count; ++t) {
                        std::vector<fastgltf::Attribute> tattrs;
                        const auto target_base = t * total_vcount;
                        for (uint32_t i = 0; i < export_count; ++i) deltas[i] = arenas.Morph.Get(record.Morph, vertex_handles[export_refs[i].Vertex], t, target_count).PositionDelta;
                        tattrs.emplace_back(fastgltf::Attribute{"POSITION", AddDataAccessor(std::span<const vec3>{deltas}, fastgltf::BufferTarget::ArrayBuffer)});
                        if (has_normal_deltas) {
                            for (uint32_t i = 0; i < export_count; ++i) deltas[i] = arenas.Morph.Get(record.Morph, vertex_handles[export_refs[i].Vertex], t, target_count).NormalDelta;
                            tattrs.emplace_back(fastgltf::Attribute{"NORMAL", AddDataAccessor(std::span<const vec3>{deltas}, fastgltf::BufferTarget::ArrayBuffer)});
                        }
                        if (has_tangent_deltas) {
                            for (uint32_t i = 0; i < export_count; ++i) deltas[i] = layout.MorphTangentDeltas[target_base + export_refs[i].Vertex];
                            tattrs.emplace_back(fastgltf::Attribute{"TANGENT", AddDataAccessor(std::span<const vec3>{deltas}, fastgltf::BufferTarget::ArrayBuffer)});
                        }
                        prim_targets.emplace_back(std::move(tattrs));
                    }
                }

                fastgltf::optional<size_t> indices_accessor;
                if (emit_indices) {
                    indices_accessor = AddDataAccessor(std::span<const uint32_t>(indices), fastgltf::BufferTarget::ElementArrayBuffer);
                }

                fastgltf::optional<size_t> material_index;
                if (prim_idx < primitive_materials.size()) {
                    const auto reg_idx = primitive_materials[prim_idx];
                    if (reg_idx < material_indices.size()) material_index = material_indices[reg_idx];
                    if (const auto baked = baked_indices.find({entity, reg_idx}); baked != baked_indices.end()) material_index = baked->second;
                }

                std::vector<fastgltf::MaterialMapping> mappings;
                if (variant_mappings && prim_idx < variant_mappings->Mappings.size()) {
                    const auto &prim_mappings = variant_mappings->Mappings[prim_idx];
                    for (size_t variant = 0; variant < prim_mappings.size(); ++variant) {
                        if (!prim_mappings[variant]) continue;
                        if (const auto material = material_indices[MaterialIndexOf(r, *prim_mappings[variant])]) mappings.push_back({variant, *material});
                    }
                }

                primitives.emplace_back(fastgltf::Primitive{
                    .attributes = std::move(prim_attrs),
                    .type = fastgltf::PrimitiveType::Triangles,
                    .targets = std::move(prim_targets),
                    .indicesAccessor = indices_accessor,
                    .materialIndex = material_index,
                    .mappings = std::move(mappings),
                });
            }

            const auto dw = LayerWeights(record, record.DefaultMorphWeights);
            if (!dw.empty()) {
                default_weights.reserve(dw.size());
                for (const auto w : dw) default_weights.emplace_back(w);
            }
            names.resize(record.MorphTargetCount);
            for (const auto &shape : record.Shapes)
                shape.EachLayer([&](const auto &l) { names[l.Layer] = l.Layer == shape.Primary.Layer ? l.Name : std::format("{} / {}", shape.Primary.Name, l.Name); });
        }

        for (const auto *entities : {&group.Lines, &group.Points}) {
            const bool lines = entities == &group.Lines;
            for (const auto entity : *entities) {
                const auto &mesh = mesh_of(entity);
                const auto read = read_of.at(entity);
                const auto &positions = loose_positions[read];
                if (positions.empty() || (lines && mesh.EdgeCount() == 0)) continue;
                const auto shape = meshes.Points(mesh.GetStoreId());
                const bool splats = meshes.HasSplats(mesh.GetStoreId());
                if (shape && !splats) {
                    if (shape->Curves) std::println(stderr, "Warning: glTF exports curve controls as points. Use Curve to Mesh to export the surface.");
                    else if (shape->Radius.Offset || shape->Ids) std::println(stderr, "Warning: glTF points omit physical widths and particle IDs.");
                }
                const auto primitive_of = meshes.VertexPrimitives(mesh.GetStoreId());
                std::map<uint32_t, std::vector<uint32_t>> by_primitive;
                if (lines) {
                    for (const auto &edge : loose_ends[read]) {
                        auto &idx = by_primitive[primitive_of.GetOr(edge.From)];
                        idx.emplace_back(mesh.VertexOrdinal(Mesh::VH{edge.From}));
                        idx.emplace_back(mesh.VertexOrdinal(Mesh::VH{edge.To}));
                    }
                } else {
                    uint32_t ordinal = 0u;
                    for (const auto v : mesh.vertices()) by_primitive[primitive_of.GetOr(*v)].push_back(ordinal++);
                }
                std::vector<fastgltf::Attribute> attrs;
                attrs.emplace_back(fastgltf::Attribute{"POSITION", AddPositionAccessor(positions)});
                if (splats) emit_splat_attrs(attrs, mesh);
                else emit_non_triangle_attrs(attrs, mesh, loose_normals[read]);
                for (const auto attribute : ExportedAttributes(meshes, mesh.GetStoreId(), false)) EmitCustom(attrs, attribute, mesh.vertices(), [](Mesh::VH v) { return *v; });
                // Emit one primitive per source material assignment using shared vertex accessors.
                // Whole-mesh point primitives use implicit indices.
                const auto materials = arenas.PrimitiveMaterials.Get(meshes.Get(mesh.GetStoreId()).PrimitiveMaterials);
                for (const auto &[primitive, indices] : by_primitive) {
                    fastgltf::optional<size_t> material;
                    if (primitive < materials.size() && materials[primitive] < material_indices.size()) material = material_indices[materials[primitive]];
                    const bool whole = !lines && by_primitive.size() == 1u;
                    push_prim(lines ? fastgltf::PrimitiveType::Lines : fastgltf::PrimitiveType::Points, std::vector{attrs}, whole ? fastgltf::optional<size_t>{} : AddDataAccessor(std::span<const uint32_t>(indices), fastgltf::BufferTarget::ElementArrayBuffer), material);
                    if (!splats) continue;
                    uses_gaussian_splatting = true;
                    primitives.back().gaussianSplatting = fastgltf::GaussianSplatting{.kernel = fastgltf::GaussianKernel::Ellipse, .colorSpace = shape->SplatFlags & SplatLinear ? fastgltf::ColorSpace::lin_rec709_display : fastgltf::ColorSpace::srgb_rec709_display};
                }
            }
        }

        if (primitives.empty()) {
            const vec3 stub{0.f, 0.f, 0.f};
            const uint32_t pos_acc = AddPositionAccessor(std::span{&stub, 1});
            std::vector<fastgltf::Attribute> attrs;
            attrs.emplace_back(fastgltf::Attribute{"POSITION", pos_acc});
            push_prim(fastgltf::PrimitiveType::Points, std::move(attrs));
        }

        asset.meshes.emplace_back(fastgltf::Mesh{.primitives = std::move(primitives), .weights = std::move(default_weights), .name = group.Name});
    }

    std::map<std::pair<state::Entity, uint32_t>, uint32_t> skin_remap;
    {
        struct SkinBinding {
            uint32_t SourceIndex;
            state::Entity Object;
            uint32_t Slot;
        };
        std::vector<SkinBinding> bindings;
        for (const auto [object, ao] : r.view<const ArmatureObject>().each()) {
            const auto &arm = r.get<const Armature>(ao.Entity);
            for (uint32_t slot = 0; slot < arm.Skins.size(); ++slot) bindings.push_back({arm.Skins[slot].SkinIndex, object, slot});
        }
        std::ranges::sort(bindings, {}, [](const auto &b) { return std::tuple{b.SourceIndex, b.Object, b.Slot}; });
        // Import names armatures after the first named skin or the file and index.
        // Store an edited armature name on the first skin if all skins are unnamed.
        std::set<state::Entity> named;
        const auto named_by_load = [prefix = std::format("{}_Armature", path.stem().string())](std::string_view name) {
            return name.starts_with(prefix) && name.size() > prefix.size() && std::ranges::all_of(name.substr(prefix.size()), [](char c) { return std::isdigit(uint8_t(c)) != 0; });
        };
        for (const auto &binding : bindings) {
            const auto &ao = r.get<const ArmatureObject>(binding.Object);
            const auto &arm = r.get<const Armature>(ao.Entity);
            const auto &skin = arm.Skins[binding.Slot];
            std::vector<size_t> joints;
            for (const auto bone : arm.JointOrderToBoneIndex[binding.Slot]) {
                if (bone < ao.BoneEntities.size()) {
                    if (const auto joint = node_index_of.find(ao.BoneEntities[bone]); joint != node_index_of.end()) joints.push_back(joint->second);
                }
            }
            if (joints.size() != skin.OrderedJointNodeIndices.size()) continue;
            fastgltf::optional<size_t> skeleton;
            if (!std::ranges::any_of(ao.BoneEntities, [&](state::Entity bone) { return r.all_of<GltfNode>(bone); })) {
                if (const auto parent = node_index_of.find(binding.Object); parent != node_index_of.end()) skeleton = parent->second;
            } else if (skin.SkeletonNodeIndex) {
                for (const auto [e, node] : r.view<const GltfNode>().each()) {
                    if (node.Index == skin.SkeletonNodeIndex && node_index_of.contains(e)) {
                        skeleton = node_index_of.at(e);
                        break;
                    }
                }
            }
            const auto ibm = [&]() -> fastgltf::optional<size_t> {
                if (skin.InverseBindMatrices.empty()) return {};
                if (skin.GeometryBind != I4) {
                    auto matrices = skin.InverseBindMatrices;
                    for (auto &m : matrices) m = m * skin.GeometryBind;
                    return AddDataAccessor(std::span<const mat4>(matrices));
                }
                return AddDataAccessor(std::span<const mat4>(skin.InverseBindMatrices));
            }();
            skin_remap[{binding.Object, binding.Slot}] = asset.skins.size();
            asset.skins.emplace_back(fastgltf::Skin{.inverseBindMatrices = ibm, .skeleton = skeleton, .joints = std::move(joints), .name = named.insert(binding.Object).second && std::ranges::all_of(arm.Skins, [](const auto &s) { return s.Name.empty(); }) && !named_by_load(GetName(r, binding.Object)) ? GetName(r, binding.Object) : skin.Name});
        }
    }

    if (r.all_of<RenderOutputs>(state::Document)) std::println(stderr, "Warning: glTF omits render settings, products, variables and passes.");
    asset.cameras.reserve(camera_entities_ordered.size());
    for (const auto entity : camera_entities_ordered) {
        const auto *node = r.try_get<const GltfNode>(entity);
        const auto optics = RestOf<CameraOptics>(r, entity);
        if (optics.ShiftX || optics.ShiftY || optics.FStop || optics.Open || optics.Close || optics.Gain() != 1 || r.all_of<CameraPlanes>(entity))
            std::println(stderr, "Warning: glTF omits lens shift, extra clipping planes, focus blur, exposure and shutter on camera '{}'.", GetName(r, entity));
        asset.cameras.emplace_back(ConvertCameraToFg(optics, node ? node->CameraName : std::string_view{}));
    }
    using ShapeKey = std::tuple<uint8_t, float, float, float, float>;
    using ShapeData = decltype(fastgltf::Shape::data);
    const auto to_fg_shape = [](const PhysicsShape &s) -> std::optional<ShapeData> {
        return std::visit(
            overloaded{
                [](const physics::Box &b) -> std::optional<ShapeData> {
                    return fastgltf::BoxShape{.size = std::bit_cast<fastgltf::math::fvec3>(b.Size)};
                },
                [](const physics::Sphere &s) -> std::optional<ShapeData> {
                    return fastgltf::SphereShape{.radius = s.Radius};
                },
                [](const physics::Capsule &c) -> std::optional<ShapeData> {
                    return fastgltf::CapsuleShape{.height = c.Height, .radiusBottom = c.RadiusBottom, .radiusTop = c.RadiusTop};
                },
                [](const physics::Cylinder &c) -> std::optional<ShapeData> {
                    return fastgltf::CylinderShape{.height = c.Height, .radiusBottom = c.RadiusBottom, .radiusTop = c.RadiusTop};
                },
                [](const physics::Plane &p) -> std::optional<ShapeData> {
                    return fastgltf::PlaneShape{.sizeX = p.SizeX.value_or(0), .sizeZ = p.SizeZ.value_or(0), .doubleSided = p.DoubleSided};
                },
                [](const auto &) -> std::optional<ShapeData> { return std::nullopt; },
            },
            s
        );
    };
    const auto shape_key = [](const ShapeData &s) -> ShapeKey {
        return std::visit(
            overloaded{
                [](const fastgltf::BoxShape &b) { return ShapeKey{0, b.size[0], b.size[1], b.size[2], 0}; },
                [](const fastgltf::SphereShape &s) { return ShapeKey{1, float(s.radius), 0, 0, 0}; },
                [](const fastgltf::CapsuleShape &c) { return ShapeKey{2, float(c.height), float(c.radiusBottom), float(c.radiusTop), 0}; },
                [](const fastgltf::CylinderShape &c) { return ShapeKey{3, float(c.height), float(c.radiusBottom), float(c.radiusTop), 0}; },
                [](const fastgltf::PlaneShape &p) { return ShapeKey{4, float(p.sizeX), float(p.sizeZ), p.doubleSided ? 1.f : 0.f, 0}; },
            },
            s
        );
    };
    std::map<ShapeKey, size_t> shape_index_by_key;
    const auto emit_shape_index = [&](const ShapeData &s) -> size_t {
        const auto key = shape_key(s);
        if (const auto it = shape_index_by_key.find(key); it != shape_index_by_key.end()) return it->second;
        asset.shapes.emplace_back(fastgltf::Shape{.data = s});
        const auto idx = asset.shapes.size() - 1;
        shape_index_by_key[key] = idx;
        return idx;
    };
    using TriggerVariant = std::variant<fastgltf::GeometryTrigger, fastgltf::NodeTrigger>;
    const auto populate_collider_extension = [&](state::Entity owner, fastgltf::PhysicsRigidBody &rb) {
        const auto *cs = r.try_get<const ColliderShape>(owner);
        if (!cs) return;
        const bool is_trigger = r.all_of<TriggerTag>(owner);
        fastgltf::optional<size_t> collider_mesh_idx;
        if (cs->MeshEntity != state::Null) {
            if (const auto mit = mesh_entity_to_index.find(cs->MeshEntity); mit != mesh_entity_to_index.end()) collider_mesh_idx = mit->second;
        }
        if (!is_trigger) {
            fastgltf::Collider collider{};
            if (auto fg_shape = to_fg_shape(cs->Shape)) {
                collider.geometry.shape = emit_shape_index(*fg_shape);
            } else if (std::holds_alternative<physics::ConvexHull>(cs->Shape)) {
                if (collider_mesh_idx) collider.geometry.mesh = *collider_mesh_idx;
                collider.geometry.convexHull = true;
            } else if (std::holds_alternative<physics::TriangleMesh>(cs->Shape)) {
                if (collider_mesh_idx) collider.geometry.mesh = *collider_mesh_idx;
            }
            if (const auto *cm = r.try_get<const ColliderMaterial>(owner)) {
                if (const auto mit = physics_material_to_index.find(cm->PhysicsMaterialEntity); mit != physics_material_to_index.end()) collider.physicsMaterial = mit->second;
                if (const auto fit = collision_filter_to_index.find(cm->CollisionFilterEntity); fit != collision_filter_to_index.end()) collider.collisionFilter = fit->second;
            }
            rb.collider = fastgltf::optional<fastgltf::Collider>{std::move(collider)};
        } else {
            fastgltf::GeometryTrigger gt{};
            if (auto fg_shape = to_fg_shape(cs->Shape)) {
                gt.geometry.shape = emit_shape_index(*fg_shape);
            } else if (collider_mesh_idx) {
                gt.geometry.mesh = *collider_mesh_idx;
                gt.geometry.convexHull = std::holds_alternative<physics::ConvexHull>(cs->Shape);
            }
            if (const auto *cm = r.try_get<const ColliderMaterial>(owner)) {
                if (const auto fit = collision_filter_to_index.find(cm->CollisionFilterEntity); fit != collision_filter_to_index.end()) gt.collisionFilter = fit->second;
            }
            rb.trigger = fastgltf::optional<TriggerVariant>{TriggerVariant{std::move(gt)}};
        }
    };

    // A bone Transform contains the live pose, while its joint node TRS contains the rest pose.
    std::unordered_map<state::Entity, Transform> bone_rest;
    for (const auto [ao_entity, ao] : r.view<const ArmatureObject>().each()) {
        const auto &arm = r.get<const Armature>(ao.Entity);
        for (uint32_t i = 0; i < ao.BoneEntities.size() && i < arm.Bones.size(); ++i) {
            if (ao.BoneEntities[i] != state::Null) bone_rest.emplace(ao.BoneEntities[i], arm.Bones[i].RestLocal);
        }
    }

    std::unordered_map<state::Entity, mat4> rest_world;
    const auto rest_world_of = [&](this const auto &self, state::Entity e) -> mat4 {
        if (const auto it = rest_world.find(e); it != rest_world.end()) return it->second;
        const auto bit = bone_rest.find(e);
        const mat4 local = bit != bone_rest.end() ? ToMatrix(bit->second) : ToMatrix(*LocalAffine(r, e, LocalPose::Authored));
        const auto parent = TransformParent(r, e);
        const mat4 world = parent != state::Null ? self(parent) * local : local;
        rest_world.emplace(e, world);
        return world;
    };

    asset.nodes.reserve(nodes.size() + transforms.Parents.size());
    bool uses_gpu_instancing = false;
    bool uses_physics_rigid_bodies = false;
    std::vector<AcousticMaterial> audio_rigid_body_materials;
    std::vector<ContactSurface> audio_rigid_body_surfaces;
    const auto dedupe = [](auto &mirror, const auto *value, auto &&emit) -> fastgltf::optional<size_t> {
        if (!value) return {};
        const auto it = std::ranges::find(mirror, *value);
        if (it != mirror.end()) return size_t(std::distance(mirror.begin(), it));
        const auto index = emit();
        mirror.emplace_back(*value);
        return index;
    };
    // Preserve original node names including absent names and use Name for new nodes.
    const auto node_name = [&](state::Entity e) {
        const auto source = PlacedSource(r, e);
        const auto *gltf_node = r.try_get<const GltfNode>(source);
        if (gltf_node && gltf_node->EmptyName) return std::string{};
        if (gltf_node && !gltf_node->Name.empty()) return gltf_node->Name;
        const auto *name = r.try_get<const Name>(source);
        return name ? name->Value : std::string{};
    };
    for (const auto &export_node : nodes) {
        const auto entity = export_node.Entity;

        std::vector<size_t> children;
        children.reserve(export_node.Children.size());
        for (const auto child : export_node.Children) children.emplace_back(nodes[child].Root);

        if (const auto *placed = export_node.Placed) {
            const auto mesh = mesh_entity_to_index.find(placed->MeshEntity);
            const auto &local = *ComposedLocal(r, entity);
            asset.nodes.emplace_back(fastgltf::Node{
                .meshIndex = mesh != mesh_entity_to_index.end() ? fastgltf::optional<size_t>{mesh->second} : fastgltf::optional<size_t>{},
                .children = std::move(children),
                .transform = Trs(local),
                .visible = visible(entity),
                .writeVisibility = export_node.AnimatedVisibility,
                .name = node_name(placed->Source),
            });
            continue;
        }
        if (export_node.OffsetOwner != state::Null) {
            const auto owner = export_node.OffsetOwner;
            const auto &cs = r.get<const ColliderShape>(owner);
            fastgltf::boxed_optional<fastgltf::PhysicsRigidBody> rb;
            populate_collider_extension(owner, rb.emplace());
            uses_physics_rigid_bodies = true;
            fastgltf::Node node{.children = std::move(children), .transform = fastgltf::TRS{.translation = std::bit_cast<fastgltf::math::fvec3>(cs.LocalOffset)}, .physicsRigidBody = std::move(rb)};
            asset.nodes.emplace_back(std::move(node));
            continue;
        }

        fastgltf::optional<size_t> mesh_index, camera_index, light_index, skin_index;
        if (const auto *inst = r.try_get<const ObjectGeometry>(entity)) {
            if (const auto it = mesh_entity_to_index.find(inst->Entity); it != mesh_entity_to_index.end()) mesh_index = it->second;
        }
        if (const auto cit = camera_entity_to_index.find(entity); cit != camera_entity_to_index.end()) camera_index = cit->second;
        if (const auto lit = light_entity_to_index.find(entity); lit != light_entity_to_index.end()) light_index = lit->second;
        if (const auto *am = r.try_get<const ArmatureModifier>(entity)) {
            if (am->DualQuaternion) std::println(stderr, "Warning: glTF uses linear skinning for '{}'.", GetName(r, entity));
            if (const auto *arm = r.try_get<const Armature>(am->ArmatureEntity); arm && am->SkinSlot < arm->Skins.size()) {
                if (const auto sit = skin_remap.find({am->ArmatureObjectEntity, am->SkinSlot}); sit != skin_remap.end()) skin_index = sit->second;
            }
        }

        const auto *gltf_node = r.try_get<const GltfNode>(entity);

        const auto &world_transform = *WorldTransformOf(r, entity);

        const auto bone_node = [&](state::Entity e) {
            const auto found = r.all_of<BoneIndex>(e) ? node_index_of.find(e) : node_index_of.end();
            return found == node_index_of.end() ? std::nullopt : std::optional{found->second};
        };
        // A mesh resting on its joint takes the joint's transform.
        const auto joint = bone_node(ParentOrNull(r, entity)) == uint32_t(&export_node - nodes.data()) ? ParentOrNull(r, entity) : entity;
        const Transform local_transform = [&] {
            if (r.all_of<ArmatureModifier>(entity)) return Transform{};
            const auto rest = bone_rest.find(joint);
            if (export_node.Parent) {
                const auto src_parent = nodes[*export_node.Parent].Entity;
                const auto parent = ParentOrNull(r, joint);
                // Preserve root joint rest transforms below an armature at the object's origin.
                const bool at_armature_origin = rest != bone_rest.end() && r.all_of<ArmatureObject>(parent) && ParentOrNull(r, parent) == src_parent && authored(parent) == Transform{};
                // A joint's node is in the rest frame of its bone.
                const bool below_bone = bone_node(parent) == export_node.Parent;
                if (src_parent != state::Null && parent != src_parent && !below_bone && !at_armature_origin) return ToTransform(Inverse(rest_world_of(src_parent)) * rest_world_of(joint));
            }
            if (rest != bone_rest.end()) return rest->second;
            return export_node.Root >= nodes.size() ? r.get<const Transform>(entity) : authored(entity);
        }();

        // EXT_mesh_gpu_instancing per-instance TRS is node.WorldTransform^-1 * instance.WorldTransform.
        std::vector<Affine> instance_worlds;
        instance_worlds.reserve(export_node.Instances.size());
        for (const auto instance : export_node.Instances) instance_worlds.emplace_back(*WorldTransformOf(r, instance));
        const bool needs_instancing = mesh_index.has_value() && instance_worlds.size() > 1;
        if (needs_instancing) uses_gpu_instancing = true;
        std::vector<fastgltf::Attribute> instancing;
        if (needs_instancing) {
            const uint32_t count = instance_worlds.size();
            const mat4 node_world_inv = Inverse(ToMatrix(world_transform));

            std::vector<vec3> translations(count);
            std::vector<vec4> rotations(count); // xyzw
            std::vector<vec3> scales(count);
            bool any_t = false, any_r = false, any_s = false;
            for (uint32_t i = 0; i < count; ++i) {
                const Transform local = ToTransform(node_world_inv * ToMatrix(instance_worlds[i]));
                translations[i] = local.P;
                rotations[i] = std::bit_cast<vec4>(local.R);
                scales[i] = local.S;
                if (local.P != vec3{0.f}) any_t = true;
                if (local.R != quat{1, 0, 0, 0}) any_r = true;
                if (local.S != vec3{1.f}) any_s = true;
            }

            const auto add_vec3 = [&](const char *name, std::span<const vec3> data) {
                instancing.emplace_back(fastgltf::Attribute{name, AddDataAccessor(data)});
            };
            if (any_t) add_vec3("TRANSLATION", translations);
            if (any_r) {
                const uint32_t acc = AddDataAccessor(std::span<const vec4>(rotations));
                instancing.emplace_back(fastgltf::Attribute{"ROTATION", acc});
            }
            if (any_s) add_vec3("SCALE", scales);
            if (!any_t && !any_r && !any_s) add_vec3("TRANSLATION", translations);
        }

        const auto *motion = r.try_get<const PhysicsMotion>(entity);
        const auto *velocity = r.try_get<const PhysicsVelocity>(entity);
        const auto *cs = r.try_get<const ColliderShape>(entity);
        const auto *tn = r.try_get<const TriggerNodes>(entity);
        const auto *pj = r.try_get<const PhysicsJoint>(entity);
        const bool is_trigger = r.all_of<TriggerTag>(entity);
        const bool cs_on_owner = cs && !export_node.OffsetChild;
        fastgltf::optional<size_t> collider_mesh_idx;
        if (cs_on_owner && cs->MeshEntity != state::Null) {
            if (const auto mit = mesh_entity_to_index.find(cs->MeshEntity); mit != mesh_entity_to_index.end()) collider_mesh_idx = mit->second;
        }

        fastgltf::boxed_optional<fastgltf::PhysicsRigidBody> physics_rigid_body;
        if (motion || cs_on_owner || tn || pj) {
            physics_rigid_body.emplace();
            uses_physics_rigid_bodies = true;

            if (motion) {
                fastgltf::Motion fg_motion{.isKinematic = motion->IsKinematic};
                if (motion->Mass) fg_motion.mass = fastgltf::optional<fastgltf::num>{*motion->Mass};
                if (motion->CenterOfMass) fg_motion.centerOfMass = std::bit_cast<fastgltf::math::fvec3>(*motion->CenterOfMass);
                if (motion->InertiaDiagonal) {
                    fg_motion.inertialDiagonal = fastgltf::optional<fastgltf::math::fvec3>{std::bit_cast<fastgltf::math::fvec3>(*motion->InertiaDiagonal)};
                    fg_motion.inertialOrientation = fastgltf::optional<fastgltf::math::fvec4>{std::bit_cast<fastgltf::math::fvec4>(motion->InertiaOrientation)};
                }
                fg_motion.gravityFactor = motion->GravityFactor;
                if (velocity) {
                    fg_motion.linearVelocity = std::bit_cast<fastgltf::math::fvec3>(velocity->Linear);
                    fg_motion.angularVelocity = std::bit_cast<fastgltf::math::fvec3>(velocity->Angular);
                }
                physics_rigid_body->motion = fastgltf::optional<fastgltf::Motion>{std::move(fg_motion)};
            }

            if (cs_on_owner) populate_collider_extension(entity, *physics_rigid_body);

            if (tn && !tn->Nodes.empty() && !(cs && is_trigger)) {
                fastgltf::NodeTrigger nt;
                for (const auto ne : tn->Nodes) {
                    if (const auto nit = node_index_of.find(ne); nit != node_index_of.end()) nt.nodes.emplace_back(nit->second);
                }
                physics_rigid_body->trigger = fastgltf::optional<TriggerVariant>{TriggerVariant{std::move(nt)}};
            }

            if (pj) {
                fastgltf::Joint joint{};
                if (const auto cit = node_index_of.find(pj->ConnectedNode); cit != node_index_of.end()) joint.connectedNode = cit->second;
                if (const auto dit = joint_description_to_index.find(pj->JointDescriptionEntity); dit != joint_description_to_index.end()) joint.joint = dit->second;
                joint.enableCollision = pj->EnableCollision;
                physics_rigid_body->joint = fastgltf::optional<fastgltf::Joint>{std::move(joint)};
            }
        }

        const auto source_matrix = gltf_node && !r.all_of<TransformStack>(entity) ? gltf_node->Matrix : std::nullopt;
        const auto fg_transform = [&]() -> std::variant<fastgltf::TRS, fastgltf::math::fmat4x4> {
            if (source_matrix) return std::bit_cast<fastgltf::math::fmat4x4>(*source_matrix);
            return Trs(local_transform);
        }();

        fastgltf::optional<fastgltf::AudioRigidBody> audio_rigid_body;
        const auto *modes = r.try_get<const ModalModes>(entity);
        const bool has_modal_model = modes && !modes->Freqs.empty();
        const auto *contact_surface = r.try_get<const ContactSurface>(entity);
        const bool has_acoustic_surface = contact_surface != nullptr;
        const auto *acoustic_material = has_modal_model || has_acoustic_surface ? r.try_get<const AcousticMaterial>(entity) : nullptr;
        const auto acoustic_material_index = dedupe(audio_rigid_body_materials, acoustic_material, [&] {
            const auto &p = acoustic_material->Properties;
            asset.acousticMaterials.emplace_back(fastgltf::AcousticMaterial{
                .density = p.Density,
                .youngsModulus = p.YoungModulus,
                .poissonRatio = p.PoissonRatio,
                .alpha = p.Alpha,
                .beta = p.Beta,
                .name = acoustic_material->Name,
            });
            return asset.acousticMaterials.size() - 1;
        });

        const auto acoustic_surface_index = dedupe(audio_rigid_body_surfaces, contact_surface, [&] {
            fastgltf::AcousticSurface out{
                .roughness = contact_surface->Roughness,
                .correlationLength = contact_surface->CorrelationLength,
                .waviness = contact_surface->Waviness,
                .wavinessLength = contact_surface->WavinessLength,
                .spectralSlope = contact_surface->SpectralSlope,
                .shortWavelength = contact_surface->ShortWavelength,
                .material = acoustic_material_index,
                .name = contact_surface->Name,
            };
            if (contact_surface->HasMeasuredProfile()) {
                out.profile = AddDataAccessor(std::span<const float>(contact_surface->Profile));
                out.sampleSpacing = contact_surface->SampleSpacing;
            }
            // Reuse the first texture for the image because the normal map ignores sampling.
            const auto *normal_image = contact_surface->NormalTexture && r.valid(contact_surface->NormalTexture->ImageEntity) ? r.try_get<const Image>(contact_surface->NormalTexture->ImageEntity) : nullptr;
            if (const auto &nt = contact_surface->NormalTexture; normal_image) {
                uint32_t texture = InvalidSlot;
                for (uint32_t t = 0; t < sa.Textures.size() && texture == InvalidSlot; ++t) {
                    if (written_texture[t] != InvalidSlot && sa.Textures[t].Images.front() == nt->ImageEntity) texture = written_texture[t];
                }
                if (texture == InvalidSlot) texture = texture_of({.Slot = normal_image->Slot}, InvalidSlot, false);
                out.normalTexture = ToFgScaledTexInfo<fastgltf::NormalTextureInfo>({.Slot = texture, .TexCoord = uv_number(nt->Uv)}, nt->Scale, nullptr, uses_texture_transform);
            }
            asset.acousticSurfaces.emplace_back(std::move(out));
            return asset.acousticSurfaces.size() - 1;
        });

        if (has_modal_model) {
            const uint32_t n_modes = modes->Freqs.size(), n_points = modes->Positions.size();

            // decayRates d = ln(1000)/T60, with d = 0 for the undamped sentinel T60 == 0.
            std::vector<float> decay_rates(n_modes);
            for (uint32_t m = 0; m < n_modes; ++m) decay_rates[m] = modes->T60s[m] > 0 ? float(Ln1000 / modes->T60s[m]) : 0.f;

            // Store shapes in mode-major order with mode m at sample i in element m*P + i.
            std::vector<vec3> shapes(n_modes * n_points);
            for (uint32_t m = 0; m < n_modes; ++m) {
                for (uint32_t i = 0; i < n_points; ++i) shapes[m * n_points + i] = modes->Shapes[i][m];
            }

            fastgltf::ModalModel model{
                .frequencies = AddDataAccessor(std::span<const float>(modes->Freqs)),
                .decayRates = AddDataAccessor(std::span<const float>(decay_rates)),
                .positions = AddDataAccessor(std::span<const vec3>(modes->Positions)),
                .shapes = AddDataAccessor(std::span<const vec3>(shapes)),
                .indices = modes->Indices.empty() ? fastgltf::optional<size_t>{} : fastgltf::optional<size_t>{AddDataAccessor(std::span<const uint32_t>(modes->Indices))},
                .material = acoustic_material_index,
                .name = node_name(entity),
            };
            if (const auto *mp = r.try_get<const MassProperties>(entity)) {
                const double rho_ratio = ModalDensityRatio(r, entity);
                const auto &q = mp->InertiaOrientation;
                const vec3 inertia = mp->InertiaDiagonal * float(rho_ratio);
                model.massProperties = fastgltf::ModalMassProperties{
                    .mass = fastgltf::num(mp->Mass * rho_ratio),
                    .centerOfMass = std::bit_cast<fastgltf::math::fvec3>(mp->CenterOfMass),
                    .inertiaDiagonal = std::bit_cast<fastgltf::math::fvec3>(inertia),
                    .inertiaOrientation = std::bit_cast<fastgltf::math::fvec4>(q),
                };
            }

            const auto *gain = r.try_get<const ModalGain>(entity);
            audio_rigid_body = fastgltf::AudioRigidBody{
                .modalModel = asset.modalModels.size(),
                .acousticSurface = acoustic_surface_index,
                .gain = fastgltf::num(gain ? gain->Value : 1.f),
            };
            asset.modalModels.emplace_back(std::move(model));
        } else if (acoustic_surface_index.has_value()) {
            audio_rigid_body = fastgltf::AudioRigidBody{.acousticSurface = acoustic_surface_index};
        }

        asset.nodes.emplace_back(fastgltf::Node{
            .meshIndex = mesh_index,
            .skinIndex = skin_index,
            .cameraIndex = camera_index,
            .lightIndex = light_index,
            .children = std::move(children),
            .transform = fg_transform,
            .visible = visible(entity),
            .writeVisibility = export_node.AnimatedVisibility,
            .instancingAttributes = std::move(instancing),
            .physicsRigidBody = std::move(physics_rigid_body),
            .audioRigidBody = audio_rigid_body,
            .name = node_name(entity),
        });
        if (mesh_index && r.all_of<MorphWeightRange, ObjectGeometry>(entity)) {
            const auto &record = RecordOf(r, r.get<const ObjectGeometry>(entity).Entity);
            const auto rest = RestWeights(r, entity);
            if (rest != record.DefaultMorphWeights || record.Shapes.size() != record.MorphTargetCount)
                asset.nodes.back().weights.assign_range(LayerWeights(record, rest));
        }
    }

    for (const auto se : image_light_scenes) {
        const auto light = RestOf<ImageLight>(r, se);
        const auto &src_ibl = std::get<PrefilteredImageLight>(light.Source);
        auto &ibl = asset.imageBasedLights.emplace_back(fastgltf::ImageBasedLight{
            .specularImageSize = src_ibl.SpecularImageSize,
            .irradianceCoefficients = std::bit_cast<std::array<fastgltf::math::fvec3, 9>>(src_ibl.IrradianceCoefficients),
            .name = src_ibl.Name,
        });
        ibl.intensity = light.Intensity;
        ibl.rotation = fastgltf::math::fquat(light.Rotation.x, light.Rotation.y, light.Rotation.z, light.Rotation.w);
        ibl.specularImages.reserve(src_ibl.SpecularImagesByMip.size());
        for (const auto &mip : src_ibl.SpecularImagesByMip) {
            std::array<size_t, 6> faces{};
            for (size_t face = 0; face < 6; ++face) faces[face] = image_index_of.at(mip[face]);
            ibl.specularImages.emplace_back(faces);
        }
    }

    for (auto &scene : asset.scenes)
        for (auto &i : scene.nodeIndices) i = nodes[i].Root;
    asset.nodes.append_range(transforms.Parents | std::views::as_rvalue);
    if (options.Warnings) {
        std::set<state::Entity> reported;
        for (const auto [e, geometry] : r.view<const ObjectGeometry>().each()) {
            const auto id = DrawnStoreId(r, geometry.Entity);
            if (!id) continue;
            const bool fog = IsFog(meshes.Get(*id)), by_depth = meshes.HasSplats(*id) && !(meshes.Points(*id)->SplatFlags & SplatByDistance);
            if ((!fog && !by_depth) || !reported.insert(geometry.Entity).second) continue;
            options.Warnings->emplace_back(fog ? std::format("The volume {} is left out because glTF has no volumes. Save a USD file to export it.", GetName(r, e)) : std::format("The splats of {} export ordered by distance from the camera because glTF has no order by depth. Save a USD file to keep it.", GetName(r, e)));
        }
        if (transforms.Sampled) options.Warnings->emplace_back("glTF samples complex transform animation. Motion between samples may differ.");
        if (transforms.Projective) options.Warnings->emplace_back("glTF saves only the affine part of projective transforms.");
    }

    asset.extensionsRequired.reserve(sa.ExtensionsRequired.size());
    for (const auto &e : sa.ExtensionsRequired) asset.extensionsRequired.emplace_back(e);

    if (std::ranges::any_of(asset.nodes, [](const auto &n) { return !n.visible || n.writeVisibility; })) asset.extensionsUsed.emplace_back("KHR_node_visibility");
    if (!asset.lights.empty()) asset.extensionsUsed.emplace_back("KHR_lights_punctual");
    if (uses_animation_pointer) asset.extensionsUsed.emplace_back("KHR_animation_pointer");
    if (uses_gaussian_splatting) asset.extensionsUsed.emplace_back("KHR_gaussian_splatting");
    if (uses_gpu_instancing) asset.extensionsUsed.emplace_back("EXT_mesh_gpu_instancing");
    if (uses_physics_rigid_bodies || !asset.physicsMaterials.empty() || !asset.collisionFilters.empty() || !asset.physicsJoints.empty()) {
        asset.extensionsUsed.emplace_back("KHR_physics_rigid_bodies");
    }
    if (!asset.shapes.empty()) asset.extensionsUsed.emplace_back("KHR_implicit_shapes");
    if (!asset.modalModels.empty() || !asset.acousticSurfaces.empty()) asset.extensionsUsed.emplace_back("KHR_audio_rigid_bodies");
    if (!asset.imageBasedLights.empty()) asset.extensionsUsed.emplace_back("EXT_lights_image_based");
    const auto any_material = [&](auto pred) { return std::ranges::any_of(asset.materials, pred); };
    if (any_material([](const auto &m) { return m.unlit; })) asset.extensionsUsed.emplace_back("KHR_materials_unlit");
    for (const auto &scalar : MaterialScalarExtensions) {
        if (any_material([&](const auto &m) { return (m.*scalar.Theirs).has_value(); })) asset.extensionsUsed.emplace_back(scalar.Name);
    }
    ForEachMaterialExtension([&](const auto &extension) {
        if (any_material([&](const auto &m) { return (m.*extension.Theirs).has_value(); })) asset.extensionsUsed.emplace_back(extension.Name);
    });
    if (const auto *mv = r.try_get<const ::MaterialVariants>(state::Document); mv && !mv->Names.empty()) {
        asset.materialVariants.reserve(mv->Names.size());
        for (const auto &v : mv->Names) asset.materialVariants.emplace_back(v);
        asset.extensionsUsed.emplace_back("KHR_materials_variants");
    }
    if (uses_texture_transform) asset.extensionsUsed.emplace_back("KHR_texture_transform");
    if (std::ranges::any_of(asset.textures, [](const auto &t) { return t.webpImageIndex.has_value(); })) {
        asset.extensionsUsed.emplace_back("EXT_texture_webp");
    }

    asset.buffers.emplace_back(fastgltf::Buffer{
        .byteLength = bin.size(),
        .data = fastgltf::sources::Vector{.bytes = std::move(bin), .mimeType = fastgltf::MimeType::None},
        .name = path.stem().string(),
    });

    asset.accessors = std::move(accessors);
    asset.bufferViews = std::move(bufferViews);

    fastgltf::FileExporter exporter;
    const auto scene_sources = scenes_ordered | std::views::transform(source_index) | std::ranges::to<std::vector>();
    // Only source nodes inherit extras.
    const auto node_sources = nodes | std::views::transform([&](const ExportNode &node) {
                                  const auto *gltf_node = node.Entity != state::Null ? r.try_get<const GltfNode>(node.Entity) : nullptr;
                                  return gltf_node ? gltf_node->Index : std::nullopt;
                              }) |
        std::ranges::to<std::vector>();
    ExportExtras extras{sa.ExtrasByEntity, scene_sources, texture_sources, node_sources, image_extras, target_names};
    exporter.setUserPointer(&extras);
    exporter.setExtrasWriteCallback(EmitExtras);
    const auto err = binary ? exporter.writeGltfBinary(asset, path) : exporter.writeGltfJson(asset, path);
    if (err != fastgltf::Error::None) {
        return std::unexpected{std::format("fastgltf export to '{}' failed: {}", path.string(), fastgltf::getErrorMessage(err))};
    }
    return {};
}

std::expected<void, std::string> SaveGltf(const std::filesystem::path &path, state::Registry &r, SaveOptions options) {
    std::vector<state::Entity> meshes;
    for (const auto e : r.view<const EvaluatedMesh>())
        if (RecordOf(r, SurfaceMesh(r, e)).CageDeform) meshes.push_back(e);
    if (meshes.empty()) return WriteGltf(path, r, options, {});
    std::expected<void, std::string> result;
    FrameReader{r, meshes}.Read(r.get<const TimelinePlayback>(state::Document).CurrentFrame, [&](std::span<const uint32_t> ids) {
        SurfaceInputs surfaces;
        for (const auto &[e, id] : std::views::zip(meshes, ids)) {
            if (!MatchesSurface(r, e, id)) {
                result = std::unexpected{"Could not refine the animated control mesh"};
                return;
            }
            surfaces.emplace(e, id);
        }
        result = WriteGltf(path, r, options, surfaces);
    });
    return result;
}
} // namespace gltf
