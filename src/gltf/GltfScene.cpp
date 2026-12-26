#include "GltfScene.h"
#include "GltfConvert.h"
#include "MaterialTable.h"
#include "project/Assets.h"

#include "File.h"
#include "Parallel.h"
#include "Profile.h"
#include "TransformMath.h"
#include "Variant.h"
#include "animation/Clips.h"
#include "animation/Fields.h"
#include "animation/MorphWeights.h"
#include "armature/Armature.h"
#include "armature/ArmatureComponents.h"
#include "audio/AudioTypes.h"
#include "audio/ContactModel.h"
#include "audio/ContactSurface.h"
#include "audio/ModalModes.h"
#include "gltf/AnimationPointers.h"
#include "mesh/MeshComponents.h"
#include "mesh/MeshCreate.h"
#include "mesh/Neighborhood.h"
#include "mesh/Splats.h"
#include "ml/Models.h"
#include "object/ObjectOps.h"
#include "render/GpuBuffers.h"
#include "render/Image.h"
#include "render/MaterialComponents.h"
#include "render/ObjectGeometry.h"
#include "scene/SceneGraph.h"
#include "scene/SceneGraphOps.h"
#include "timeline/Timeline.h"
#include "viewport/ViewportEvents.h"

#include "meshoptimizer.h"

#include "numeric/FastGltf.h"
#include <fastgltf/core.hpp>
#include <numeric>
#include <simdjson.h>

namespace gltf {
using namespace detail;
namespace {
std::string Minify(std::string_view json) {
    if (json.empty()) return {};
    std::string out(json.size(), '\0');
    size_t size = 0;
    if (simdjson::minify(json.data(), json.size(), out.data(), size) != simdjson::SUCCESS) return std::string{json};
    out.resize(size);
    return out;
}
void CollectExtras(std::string_view extras, size_t idx, fastgltf::Category cat, void *userPtr) {
    if (!userPtr) return;
    static_cast<ExtrasMap *>(userPtr)->emplace(ExtrasKey(uint32_t(cat), idx), Minify(extras));
}
std::optional<uint32_t> ToIndex(size_t index, size_t upper_bound) {
    if (index >= upper_bound) return {};
    return index;
}
std::optional<uint32_t> ToIndex(const fastgltf::optional<size_t> &index, size_t upper_bound) {
    if (!index) return {};
    return ToIndex(*index, upper_bound);
}
std::optional<SamplerFilter> ToFilter(const fastgltf::optional<fastgltf::Filter> &filter) {
    if (!filter) return {};
    return detail::ToFilter(*filter);
}

vec2 ToVec2(const fastgltf::math::nvec2 &v) { return std::bit_cast<vec2>(v); }
vec3 ToVec3(const fastgltf::math::nvec3 &v) { return std::bit_cast<vec3>(v); }
vec4 ToVec4(const fastgltf::math::nvec4 &v) { return std::bit_cast<vec4>(v); }
quat ToQuat(const fastgltf::math::fquat &q) { return std::bit_cast<quat>(q); }
Transform TrsToTransform(const fastgltf::TRS &trs) { return {.P = ToVec3(trs.translation), .R = UnitRotation(ToQuat(trs.rotation)), .S = ToVec3(trs.scale)}; }

::TextureInfo ToTextureIndex(const auto &opt, const fastgltf::Asset &asset, TextureTransformMeta *meta = nullptr) {
    if (!opt) return {};
    const auto texture_index = ToIndex(opt->textureIndex, asset.textures.size());
    if (!texture_index) return {};
    ::TextureInfo out{.Slot = *texture_index, .TexCoord = uint16_t(std::min<size_t>(opt->texCoordIndex, UINT16_MAX))};
    if (meta) meta->SourceBaseTexCoord = uint32_t(opt->texCoordIndex);
    if (opt->transform) {
        if (meta) meta->SourceHadExtension = true;
        out.UvRotation = opt->transform->rotation;
        out.UvOffset = ToVec2(opt->transform->uvOffset);
        out.UvScale = ToVec2(opt->transform->uvScale);
        if (const auto tc_override = ToIndex(opt->transform->texCoordIndex, std::numeric_limits<uint32_t>::max())) {
            if (meta) meta->SourceTexCoordOverride = tc_override;
            out.TexCoord = uint16_t(std::min(*tc_override, uint32_t(UINT16_MAX)));
        }
    }
    return out;
}

template<typename O, typename T, typename OF, typename TF>
void ReadField(O &ours, const T &theirs, const MaterialField<O, T, OF, TF> &field, const fastgltf::Asset &asset) {
    if constexpr (std::same_as<OF, ::TextureInfo>) ours.*field.Ours = ToTextureIndex(theirs.*field.Theirs, asset);
    else if constexpr (std::same_as<OF, TextureChannel>) (ours.*field.Ours).Texture = ToTextureIndex(theirs.*field.Theirs, asset);
    else ours.*field.Ours = std::bit_cast<OF>(theirs.*field.Theirs);
}
template<typename O, typename T>
void ReadField(O &ours, const T &theirs, const MaterialNormalField<O, T> &field, const fastgltf::Asset &asset) {
    const auto &texture = theirs.*field.Theirs;
    ours.*field.Texture = ToTextureIndex(texture, asset);
    ours.*field.Scale = vec2{texture ? texture->scale : 1.f};
}
template<typename O, typename T>
void ReadField(O &ours, const T &theirs, const MaterialDistanceField<O, T> &field, const fastgltf::Asset &) {
    const auto distance = theirs.*field.Theirs;
    ours.*field.Ours = std::isinf(distance) || distance <= 0.f ? 0.f : distance;
}

struct SourceImage {
    std::variant<std::string, std::vector<std::byte>> Source;
    MimeType MimeType;
    std::string Name;
    ImageSourceMeta Meta;
};
// Infer missing MIME types from image files.
std::expected<SourceImage, std::string> ReadImage(const state::Registry &r, const fastgltf::Asset &asset, uint32_t image_index, const std::filesystem::path &base_dir) {
    const auto &image = asset.images[image_index];
    SourceImage out{.MimeType = MimeType::None, .Name = std::string{image.name}};
    const auto copy_bytes = [&out](const auto &data, fastgltf::MimeType mime_type) {
        std::vector<std::byte> bytes(data.size());
        std::memcpy(bytes.data(), data.data(), data.size());
        out.MimeType = ToMimeType(mime_type);
        if (out.MimeType == MimeType::None) out.MimeType = SniffMimeType(bytes);
        out.Source = std::move(bytes);
        out.Meta.Unnamed = out.Name.empty();
    };
    if (const auto *uri = std::get_if<fastgltf::sources::URI>(&image.data)) {
        if (!uri->uri->isLocalPath()) return std::unexpected{std::format("glTF image {} URI '{}' is not a local path.", image_index, uri->uri->string())};
        auto image_path = uri->uri->fspath();
        if (image_path.is_relative()) image_path = base_dir / image_path;
        image_path = image_path.lexically_normal();
        out.MimeType = ToMimeType(uri->mimeType);
        out.Meta.DeclaredMimeType = uri->mimeType != fastgltf::MimeType::None;
        if (out.MimeType == MimeType::None) {
            const auto head = File::ReadHead(image_path, 256);
            if (!head) return std::unexpected{head.error()};
            out.MimeType = SniffMimeType(*head);
        } else if (std::error_code ec; !std::filesystem::is_regular_file(image_path, ec)) {
            return std::unexpected{std::format("Failed to open '{}'.", image_path.string())};
        }
        out.Source = project::AssetReference(r, image_path).string();
    } else if (const auto *buffer_view = std::get_if<fastgltf::sources::BufferView>(&image.data)) {
        if (buffer_view->bufferViewIndex >= asset.bufferViews.size()) {
            return std::unexpected{std::format("glTF image {} references invalid bufferView index {}.", image_index, buffer_view->bufferViewIndex)};
        }
        copy_bytes(fastgltf::DefaultBufferDataAdapter{}(asset, buffer_view->bufferViewIndex), buffer_view->mimeType);
    } else if (const auto *array = std::get_if<fastgltf::sources::Array>(&image.data)) {
        copy_bytes(array->bytes, array->mimeType);
        out.Meta.DataUri = true;
    } else {
        return std::unexpected{std::format("glTF image {} has no supported data source.", image_index)};
    }
    return out;
}

bool IsTriangleType(fastgltf::PrimitiveType type) {
    return type == fastgltf::PrimitiveType::Triangles || type == fastgltf::PrimitiveType::TriangleStrip || type == fastgltf::PrimitiveType::TriangleFan;
}
std::optional<uint32_t> TexcoordSet(std::string_view attribute) {
    constexpr std::string_view Prefix{"TEXCOORD_"};
    uint32_t set = 0;
    if (!attribute.starts_with(Prefix) || std::from_chars(attribute.data() + Prefix.size(), attribute.data() + attribute.size(), set).ec != std::errc{}) return {};
    return set;
}

// The bit of a source layout's flags that records an attribute.
uint32_t AttributeFlagOf(std::string_view attribute) {
    if (attribute == "NORMAL") return MeshAttributeBit_Normal;
    if (attribute == "TANGENT") return MeshAttributeBit_Tangent;
    if (attribute == "COLOR_0") return MeshAttributeBit_Color0;
    const auto set = TexcoordSet(attribute);
    return set ? TexcoordBit(*set) : 0u;
}

// Read normals, colors, application-specific attributes, and the tangents and texture coordinates of triangles.
std::expected<void, std::string> AppendAttributes(const fastgltf::Asset &asset, const fastgltf::Primitive &primitive, ::MeshAttributes &attrs, uint32_t base_vertex, size_t count) {
    const auto extend = [](CustomAttribute &custom, size_t vertices) {
        const auto n = AttributeComponents(custom.Type);
        // Vertices of primitives without texture coordinates sample the image origin.
        const auto missing = custom.OnCorners && custom.Type == AttributeType::Vec2 ? AttributeValue{0u, std::bit_cast<uint32_t>(1.f)} : MissingValue(custom.Name.data());
        for (auto i = custom.Words.size(); i < vertices * n; ++i) custom.Words.push_back(missing[i % n]);
    };
    const auto append = [&](std::string_view name, AttributeType type, bool on_corners, const auto &values) -> std::expected<void, std::string> {
        auto custom = std::ranges::find_if(attrs.Custom, [&](const auto &c) { return NameView(c.Name) == name; });
        if (custom == attrs.Custom.end()) {
            custom = attrs.Custom.insert(attrs.Custom.end(), {.Name = AttributeNameOf(name), .Type = type, .Words = {}, .OnCorners = on_corners});
            extend(*custom, base_vertex);
        } else if (custom->Type != type) {
            return std::unexpected{std::format("glTF attribute {} changes type between primitives of a mesh.", name)};
        }
        const auto bytes = std::as_bytes(std::span{values});
        const auto first = custom->Words.size();
        custom->Words.resize(first + bytes.size() / sizeof(uint32_t));
        std::memcpy(custom->Words.data() + first, bytes.data(), bytes.size());
        return {};
    };
    const bool triangles = IsTriangleType(primitive.type);
    for (const auto &attribute : primitive.attributes) {
        const std::string_view source{attribute.name};
        const auto uv_set = triangles ? TexcoordSet(source) : std::nullopt;
        const bool normal = source == "NORMAL", color = source == "COLOR_0", tangent = triangles && source == "TANGENT";
        if (!uv_set && !normal && !color && !tangent && !source.starts_with('_')) continue;
        const auto name = uv_set ? UvSetName(*uv_set) : std::string{tangent ? TangentName : source};
        const auto &accessor = asset.accessors[attribute.accessorIndex];
        if (accessor.count != count) return std::unexpected{std::format("glTF primitive {} count ({}) must match POSITION count ({}).", source, accessor.count, count)};
        if (name.size() >= AttributeName{}.size()) {
            std::println(stderr, "Warning: glTF attribute {} exceeds {} bytes; ignoring it.", name, AttributeName{}.size() - 1u);
            continue;
        }
        if (normal) {
            if (!attrs.Normals) attrs.Normals.emplace();
            attrs.Normals->Values.resize(base_vertex + count);
            fastgltf::copyFromAccessor<vec3>(asset, accessor, &attrs.Normals->Values[base_vertex]);
            continue;
        }
        if (color) {
            const bool opaque = accessor.type == fastgltf::AccessorType::Vec3;
            if (!opaque && accessor.type != fastgltf::AccessorType::Vec4) return std::unexpected{std::format("glTF primitive COLOR_0 accessor type must be VEC3 or VEC4, got type {}.", int(accessor.type))};
            std::vector<vec3> colors(count);
            if (opaque) fastgltf::copyFromAccessor<vec3>(asset, accessor, colors.data());
            else {
                std::vector<vec4> values(count);
                fastgltf::copyFromAccessor<vec4>(asset, accessor, values.data());
                std::ranges::transform(values, colors.begin(), [](const vec4 &c) { return vec3{c.x, c.y, c.z}; });
                if (auto result = append(OpacityName, AttributeType::Float, false, values | std::views::transform(&vec4::w) | std::ranges::to<std::vector>()); !result) return result;
            }
            if (auto result = append(ColorName, AttributeType::Vec3, false, colors); !result) return result;
            continue;
        }
        const bool integer = accessor.type == fastgltf::AccessorType::Scalar && accessor.componentType != fastgltf::ComponentType::Float && !accessor.normalized;
        AttributeType type;
        switch (accessor.type) {
            case fastgltf::AccessorType::Scalar: type = integer ? AttributeType::Int : AttributeType::Float; break;
            case fastgltf::AccessorType::Vec2: type = AttributeType::Vec2; break;
            case fastgltf::AccessorType::Vec3: type = AttributeType::Vec3; break;
            case fastgltf::AccessorType::Vec4: type = AttributeType::Vec4; break;
            default: return std::unexpected{std::format("glTF attribute {} must be a scalar or a vector.", name)};
        }
        const auto appended = WithAttributeScalar(type, [&]<AttributeScalar T>() -> std::expected<void, std::string> {
            if constexpr (std::same_as<T, bool>) {
                std::unreachable();
            } else {
                std::vector<T> values(count);
                fastgltf::copyFromAccessor<T>(asset, accessor, values.data());
                if constexpr (std::same_as<T, vec2>) {
                    // Texture coordinates have V up on meshes and V down in glTF.
                    if (uv_set)
                        for (auto &uv : values) uv.y = 1.f - uv.y;
                }
                return append(name, type, uv_set || tangent, values);
            }
        });
        if (!appended) return appended;
    }
    if (attrs.Normals) attrs.Normals->Values.resize(base_vertex + count);
    for (auto &custom : attrs.Custom) extend(custom, base_vertex + count);
    return {};
}

// Return no values for an attribute that is missing or has another type.
template<typename T> std::vector<T> AttributeValues(const fastgltf::Asset &asset, const fastgltf::Primitive &primitive, std::string_view name) {
    const auto found = primitive.findAttribute(name);
    if (found == primitive.attributes.end()) return {};
    const auto &accessor = asset.accessors[found->accessorIndex];
    if (accessor.type != fastgltf::ElementTraits<T>::type) return {};
    std::vector<T> values(accessor.count);
    fastgltf::copyFromAccessor<T>(asset, accessor, values.data());
    return values;
}

// Return nothing for a primitive that shows no splats, or whose splats are invalid.
std::expected<std::optional<MeshSource>, std::string> ReadSplats(const fastgltf::Asset &asset, const fastgltf::Primitive &primitive, std::string_view mesh) {
    if (!primitive.gaussianSplatting) return {};
    const auto warn = [&](std::string_view problem) { std::println(stderr, "Warning: glTF mesh '{}' {}.", mesh, problem); };
    const auto positions = AttributeValues<vec3>(asset, primitive, "POSITION");
    const auto rotations = AttributeValues<vec4>(asset, primitive, SplatRotation);
    const auto scales = AttributeValues<vec3>(asset, primitive, SplatScale);
    const auto opacities = AttributeValues<float>(asset, primitive, SplatOpacity);
    std::array<std::vector<vec3>, MaxHarmonics> harmonics;
    ParallelFor(MaxHarmonics, [&](uint32_t k) { harmonics[k] = AttributeValues<vec3>(asset, primitive, SplatHarmonic(k)); });
    const auto count = positions.size();
    const auto partial = [&](const auto &values) { return values.size() != count; };
    // Use the degrees below the first one without all of its coefficients.
    const auto sides = uint32_t(std::sqrt(float(std::ranges::find_if(harmonics, partial) - harmonics.begin())));
    const uint32_t harmonic_count = sides * sides;
    if (primitive.type != fastgltf::PrimitiveType::Points || count == 0 || partial(rotations) || partial(scales) || partial(opacities) || harmonic_count == 0) {
        warn("has splats without points or required attributes, which load without their splats");
        return {};
    }
    if (std::ranges::any_of(harmonics | std::views::drop(harmonic_count), [](const auto &values) { return !values.empty(); })) warn("has splats with incomplete harmonics, which load without the incomplete degrees");
    const auto &splatting = *primitive.gaussianSplatting;
    if (splatting.kernel == fastgltf::GaussianKernel::Unknown) warn("has splats with an unsupported kernel, which load as ellipses");
    if (splatting.projection == fastgltf::Projection::Unknown) warn("has splats with an unsupported projection, which load with a perspective one");
    if (splatting.sortingMethod == fastgltf::SortingMethod::Unknown) warn("has splats with an unsupported order, which load ordered by distance from the camera");
    if (splatting.colorSpace == fastgltf::ColorSpace::Unknown) warn("has splats in an unsupported color space, which load as sRGB");

    fastgltf::Primitive others{.type = primitive.type};
    std::ranges::copy_if(primitive.attributes, std::back_inserter(others.attributes), [](const auto &attribute) { return attribute.name.starts_with('_'); });
    ::MeshAttributes attrs;
    if (auto appended = AppendAttributes(asset, others, attrs, 0u, count); !appended) return std::unexpected{std::move(appended.error())};
    return SplatCloud({
        .Count = uint32_t(count),
        .HarmonicCount = harmonic_count,
        .Flags = SplatByDistance | (splatting.colorSpace == fastgltf::ColorSpace::lin_rec709_display ? SplatLinear : 0u),
        .Position = [&](uint32_t i) { return positions[i]; },
        .Rotation = [&](uint32_t i) { return std::bit_cast<quat>(rotations[i]); },
        .Scale = [&](uint32_t i) { return scales[i]; },
        .Opacity = [&](uint32_t i) { return opacities[i]; },
        .Harmonics = [&](uint32_t i, std::span<vec3> out) {
            for (uint32_t k = 0; k < out.size(); ++k) out[k] = harmonics[k][i]; },
        .Attributes = std::move(attrs.Custom),
    });
}

std::vector<uint32_t> ReadIndices(const fastgltf::Asset &asset, const fastgltf::Primitive &primitive, size_t vertex_count) {
    std::vector<uint32_t> indices;
    if (primitive.indicesAccessor) {
        const auto &index_accessor = asset.accessors[*primitive.indicesAccessor];
        indices.resize(index_accessor.count);
        fastgltf::copyFromAccessor<uint32_t>(asset, index_accessor, indices.data());
    } else {
        indices.resize(vertex_count);
        std::ranges::iota(indices, 0u);
    }
    return indices;
}

std::expected<void, std::string> AppendNonTrianglePrimitive(const fastgltf::Asset &asset, const fastgltf::Primitive &primitive, ::MeshData &target, ::MeshAttributes &attrs) {
    const auto position_it = primitive.findAttribute("POSITION");
    if (position_it == primitive.attributes.end()) return {};

    const auto &position_accessor = asset.accessors[position_it->accessorIndex];
    if (position_accessor.count == 0) return {};

    const uint32_t base_vertex = target.Positions.size();
    target.Positions.resize(base_vertex + position_accessor.count);
    fastgltf::copyFromAccessor<vec3>(asset, position_accessor, &target.Positions[base_vertex]);

    if (auto result = AppendAttributes(asset, primitive, attrs, base_vertex, position_accessor.count); !result) return result;

    if (primitive.type == fastgltf::PrimitiveType::Points) return {};

    const auto indices = ReadIndices(asset, primitive, position_accessor.count);

    switch (primitive.type) {
        case fastgltf::PrimitiveType::Points:
        case fastgltf::PrimitiveType::Triangles:
        case fastgltf::PrimitiveType::TriangleStrip:
        case fastgltf::PrimitiveType::TriangleFan:
            break;
        case fastgltf::PrimitiveType::Lines:
            for (uint32_t i = 0; i + 1 < indices.size(); i += 2) target.Edges.emplace_back(std::array{base_vertex + indices[i], base_vertex + indices[i + 1]});
            break;
        case fastgltf::PrimitiveType::LineStrip:
            for (uint32_t i = 0; i + 1 < indices.size(); ++i) target.Edges.emplace_back(std::array{base_vertex + indices[i], base_vertex + indices[i + 1]});
            break;
        case fastgltf::PrimitiveType::LineLoop:
            for (uint32_t i = 0; i + 1 < indices.size(); ++i) target.Edges.emplace_back(std::array{base_vertex + indices[i], base_vertex + indices[i + 1]});
            if (indices.size() >= 2) target.Edges.emplace_back(std::array{base_vertex + indices.back(), base_vertex + indices.front()});
            break;
    }
    return {};
}

std::expected<void, std::string> AppendPrimitive(
    const fastgltf::Asset &asset,
    const fastgltf::Primitive &primitive,
    ::MeshData &mesh,
    ::MeshAttributes &attrs,
    std::optional<ArmatureDeformData> &deform,
    std::optional<MorphTargetData> &morph,
    uint32_t total_vertex_count
) {
    if (!IsTriangleType(primitive.type)) return {};

    const auto position_it = primitive.findAttribute("POSITION");
    if (position_it == primitive.attributes.end()) return {};

    const bool has_joints = primitive.findAttribute("JOINTS_0") != primitive.attributes.end();
    const bool has_weights = primitive.findAttribute("WEIGHTS_0") != primitive.attributes.end();
    if (has_joints != has_weights) return std::unexpected{"glTF primitive has JOINTS_0 without WEIGHTS_0 (or vice versa)."};

    const auto &position_accessor = asset.accessors[position_it->accessorIndex];
    if (position_accessor.count == 0) return {};

    const uint32_t base_vertex = mesh.Positions.size();
    mesh.Positions.resize(base_vertex + position_accessor.count);
    fastgltf::copyFromAccessor<vec3>(asset, position_accessor, &mesh.Positions[base_vertex]);

    const auto vertex_count = position_accessor.count;
    if (auto result = AppendAttributes(asset, primitive, attrs, base_vertex, vertex_count); !result) return result;

    std::vector<std::pair<const fastgltf::Accessor *, const fastgltf::Accessor *>> influence_accessors;
    for (uint32_t set_index = 0; has_joints; ++set_index) {
        const auto j_name = std::format("JOINTS_{}", set_index);
        const auto w_name = std::format("WEIGHTS_{}", set_index);
        const auto j_it = primitive.findAttribute(j_name);
        const auto w_it = primitive.findAttribute(w_name);
        if (j_it == primitive.attributes.end() && w_it == primitive.attributes.end()) break;
        if ((j_it == primitive.attributes.end()) != (w_it == primitive.attributes.end())) {
            return std::unexpected{std::format("glTF primitive has {} without {} (or vice versa).", j_name, w_name)};
        }

        const auto &j_acc = asset.accessors[j_it->accessorIndex];
        const auto &w_acc = asset.accessors[w_it->accessorIndex];
        if (j_acc.count != position_accessor.count || w_acc.count != position_accessor.count) {
            return std::unexpected{std::format(
                "glTF primitive skin attribute counts must match POSITION count (POSITION={}, {}={}, {}={}).",
                position_accessor.count, j_name, j_acc.count, w_name, w_acc.count
            )};
        }
        influence_accessors.emplace_back(&j_acc, &w_acc);
    }

    if (has_joints && !deform) deform.emplace(ArmatureDeformData{.Groups = uint32_t(influence_accessors.size())});
    const bool mesh_has_skin = deform && (!deform->Joints.empty() || !deform->Weights.empty());
    if (mesh_has_skin &&
        (deform->Joints.size() != size_t(base_vertex) * deform->Groups ||
         deform->Weights.size() != size_t(base_vertex) * deform->Groups)) {
        return std::unexpected{"glTF primitive append encountered inconsistent skin channel sizes."};
    }

    if (has_joints || mesh_has_skin) {
        // Widen all prior vertices when a primitive introduces more influence sets.
        if (const auto groups = uint32_t(influence_accessors.size()); groups > deform->Groups) {
            ArmatureDeformData wide{.Groups = groups, .Joints = std::vector(size_t(base_vertex) * groups, uvec4{0}), .Weights = std::vector(size_t(base_vertex) * groups, vec4{0})};
            for (size_t v = 0; v < base_vertex; ++v) {
                std::copy_n(deform->Joints.begin() + v * deform->Groups, deform->Groups, wide.Joints.begin() + v * groups);
                std::copy_n(deform->Weights.begin() + v * deform->Groups, deform->Groups, wide.Weights.begin() + v * groups);
            }
            *deform = std::move(wide);
        }
        deform->Joints.resize(mesh.Positions.size() * deform->Groups, uvec4{0});
        deform->Weights.resize(mesh.Positions.size() * deform->Groups, vec4{0});
    }

    if (has_joints && deform->Groups == 1u) {
        fastgltf::copyFromAccessor<uvec4>(asset, *influence_accessors.front().first, &deform->Joints[base_vertex]);
        fastgltf::copyFromAccessor<vec4>(asset, *influence_accessors.front().second, &deform->Weights[base_vertex]);
    } else if (has_joints) {
        const auto groups = size_t(deform->Groups);
        for (size_t set_index = 0; set_index < influence_accessors.size(); ++set_index) {
            const auto at = size_t(base_vertex) * groups + set_index;
            fastgltf::iterateAccessorWithIndex<uvec4>(asset, *influence_accessors[set_index].first, [&](const uvec4 &j, size_t i) { deform->Joints[at + i * groups] = j; });
            fastgltf::iterateAccessorWithIndex<vec4>(asset, *influence_accessors[set_index].second, [&](const vec4 &w, size_t i) { deform->Weights[at + i * groups] = w; });
        }
    }

    // Each primitive owns a vertex range in every mesh-wide morph target.
    if (!primitive.targets.empty()) {
        const uint32_t target_count = primitive.targets.size();
        if (!morph) {
            morph.emplace();
            morph->TargetCount = target_count;
            morph->PositionDeltas.assign(size_t(target_count) * total_vertex_count, vec3{0.f});
        }
        if (morph->TargetCount != target_count) return std::unexpected{"glTF primitive morph target count mismatch between primitives of the same mesh."};

        const auto any_target_has = [&](std::string_view name) {
            for (uint32_t t = 0; t < target_count; ++t) {
                if (primitive.findTargetAttribute(t, name) != primitive.targets[t].end()) return true;
            }
            return false;
        };
        if (morph->NormalDeltas.empty() && any_target_has("NORMAL")) morph->NormalDeltas.assign(size_t(target_count) * total_vertex_count, vec3{0.f});
        if (morph->TangentDeltas.empty() && any_target_has("TANGENT")) morph->TangentDeltas.assign(size_t(target_count) * total_vertex_count, vec3{0.f});
        const auto copy_target = [&](uint32_t t, std::string_view name, std::vector<vec3> &channel) {
            if (channel.empty()) return;
            const auto it = primitive.findTargetAttribute(t, name);
            if (it == primitive.targets[t].end()) return;
            const auto &accessor = asset.accessors[it->accessorIndex];
            if (accessor.count == vertex_count) fastgltf::copyFromAccessor<vec3>(asset, accessor, &channel[size_t(t) * total_vertex_count + base_vertex]);
        };
        for (uint32_t t = 0; t < target_count; ++t) {
            copy_target(t, "POSITION", morph->PositionDeltas);
            copy_target(t, "NORMAL", morph->NormalDeltas);
            copy_target(t, "TANGENT", morph->TangentDeltas);
        }
    }

    if (primitive.type == fastgltf::PrimitiveType::Triangles) {
        const auto index_count = primitive.indicesAccessor ? asset.accessors[*primitive.indicesAccessor].count : position_accessor.count;
        if (index_count >= 3 && index_count % 3 == 0) {
            const auto corners = mesh.AddTriangleCorners(uint32_t(index_count));
            if (primitive.indicesAccessor) {
                fastgltf::copyFromAccessor<uint32_t>(asset, asset.accessors[*primitive.indicesAccessor], corners.data());
                if (base_vertex != 0) {
                    for (auto &corner : corners) corner += base_vertex;
                }
            } else {
                std::ranges::iota(corners, base_vertex);
            }
            return {};
        }
    }

    const auto indices = ReadIndices(asset, primitive, position_accessor.count);
    if (indices.size() < 3) return {};

    const auto add_triangle = [&mesh](uint32_t a, uint32_t b, uint32_t c) {
        mesh.AddFace(std::array{a, b, c});
    };
    if (primitive.type == fastgltf::PrimitiveType::TriangleStrip) {
        mesh.ReserveFaces(uint32_t(indices.size()) - 2u, 3u);
        for (uint32_t i = 0; i + 2 < indices.size(); ++i) {
            if (i % 2 == 0) add_triangle(base_vertex + indices[i], base_vertex + indices[i + 1], base_vertex + indices[i + 2]);
            else add_triangle(base_vertex + indices[i + 1], base_vertex + indices[i], base_vertex + indices[i + 2]);
        }
    } else if (primitive.type == fastgltf::PrimitiveType::TriangleFan) {
        mesh.ReserveFaces(uint32_t(indices.size()) - 2u, 3u);
        for (uint32_t i = 1; i + 1 < indices.size(); ++i) {
            add_triangle(base_vertex + indices[0], base_vertex + indices[i], base_vertex + indices[i + 1]);
        }
    } else {
        mesh.ReserveFaces(uint32_t(indices.size()) / 3u, 3u);
        for (uint32_t i = 0; i + 2 < indices.size(); i += 3) {
            add_triangle(base_vertex + indices[i], base_vertex + indices[i + 1], base_vertex + indices[i + 2]);
        }
    }
    return {};
}

// Meshopt compressed data uses buffer indices.
std::optional<std::span<const std::byte>> BufferBytes(const fastgltf::Buffer &buffer) {
    return std::visit(
        fastgltf::visitor{
            [](const fastgltf::sources::Array &a) -> std::optional<std::span<const std::byte>> { return std::span{a.bytes.data(), a.bytes.size()}; },
            [](const fastgltf::sources::Vector &v) -> std::optional<std::span<const std::byte>> { return std::span{v.bytes.data(), v.bytes.size()}; },
            [](const fastgltf::sources::ByteView &b) -> std::optional<std::span<const std::byte>> { return b.bytes; },
            [](const auto &) -> std::optional<std::span<const std::byte>> { return std::nullopt; },
        },
        buffer.data
    );
}

std::expected<void, std::string> DecodeMeshoptCompression(fastgltf::Asset &asset) {
    using fastgltf::MeshoptCompressionMode, fastgltf::MeshoptCompressionFilter;
    for (auto &view : asset.bufferViews) {
        if (!view.meshoptCompression) continue;
        const auto &comp = *view.meshoptCompression;
        if (comp.bufferIndex >= asset.buffers.size()) return std::unexpected{"references an invalid buffer index"};
        const auto source = BufferBytes(asset.buffers[comp.bufferIndex]);
        if (!source) return std::unexpected{"source buffer has no readable data"};
        if (comp.byteOffset + comp.byteLength > source->size()) return std::unexpected{"source range is out of bounds"};

        const auto *src = reinterpret_cast<const unsigned char *>(source->data() + comp.byteOffset);
        fastgltf::static_vector<std::byte> decoded(fastgltf::for_overwrite, comp.count * comp.byteStride);
        auto *dst = reinterpret_cast<unsigned char *>(decoded.data());
        const int rc = [&] {
            switch (comp.mode) {
                case MeshoptCompressionMode::Attributes: return meshopt_decodeVertexBuffer(dst, comp.count, comp.byteStride, src, comp.byteLength);
                case MeshoptCompressionMode::Triangles: return meshopt_decodeIndexBuffer(dst, comp.count, comp.byteStride, src, comp.byteLength);
                case MeshoptCompressionMode::Indices: return meshopt_decodeIndexSequence(dst, comp.count, comp.byteStride, src, comp.byteLength);
            }
            return -1;
        }();
        if (rc != 0) return std::unexpected{"decode failed"};

        switch (comp.filter) {
            case MeshoptCompressionFilter::None: break;
            case MeshoptCompressionFilter::Octahedral: meshopt_decodeFilterOct(dst, comp.count, comp.byteStride); break;
            case MeshoptCompressionFilter::Quaternion: meshopt_decodeFilterQuat(dst, comp.count, comp.byteStride); break;
            case MeshoptCompressionFilter::Exponential: meshopt_decodeFilterExp(dst, comp.count, comp.byteStride); break;
            case MeshoptCompressionFilter::Color: meshopt_decodeFilterColor(dst, comp.count, comp.byteStride); break;
        }

        const auto decoded_length = decoded.size();
        auto &new_buffer = asset.buffers.emplace_back();
        new_buffer.byteLength = decoded_length;
        new_buffer.data = fastgltf::sources::Array{std::move(decoded)};
        view.bufferIndex = asset.buffers.size() - 1;
        view.byteOffset = 0;
        view.byteLength = decoded_length;
        view.meshoptCompression.reset();
    }
    return {};
}

// Resolve bare filenames against the working directory because the parser rejects empty resource paths.
std::filesystem::path AbsoluteScenePath(const std::filesystem::path &p) {
    return p.is_absolute() ? p : std::filesystem::absolute(p);
}

std::expected<fastgltf::Asset, LoadError> ParseAsset(const std::filesystem::path &given_path, ExtrasMap *extras_out = nullptr) {
    const auto path = AbsoluteScenePath(given_path);
    if (std::error_code ec; !std::filesystem::exists(path, ec)) {
        return std::unexpected{LoadError{.Message = "File does not exist"}};
    }
    auto gltf_file = fastgltf::MappedGltfFile::FromPath(path);
    if (gltf_file.error() != fastgltf::Error::None) return std::unexpected{LoadError{.Message = std::format("Failed to open glTF: {}", fastgltf::getErrorMessage(gltf_file.error()))}};

    static constexpr auto EnabledExtensions = fastgltf::Extensions::KHR_mesh_quantization | fastgltf::Extensions::EXT_meshopt_compression | fastgltf::Extensions::KHR_meshopt_compression | fastgltf::Extensions::EXT_mesh_gpu_instancing | fastgltf::Extensions::KHR_lights_punctual | fastgltf::Extensions::EXT_lights_image_based | fastgltf::Extensions::KHR_texture_transform | fastgltf::Extensions::KHR_materials_emissive_strength | fastgltf::Extensions::KHR_materials_unlit | fastgltf::Extensions::KHR_texture_basisu | fastgltf::Extensions::EXT_texture_webp | fastgltf::Extensions::KHR_materials_specular | fastgltf::Extensions::KHR_materials_sheen | fastgltf::Extensions::KHR_materials_ior | fastgltf::Extensions::KHR_materials_dispersion | fastgltf::Extensions::KHR_materials_transmission | fastgltf::Extensions::KHR_materials_diffuse_transmission | fastgltf::Extensions::KHR_materials_volume | fastgltf::Extensions::KHR_materials_clearcoat | fastgltf::Extensions::KHR_materials_anisotropy | fastgltf::Extensions::KHR_materials_iridescence | fastgltf::Extensions::KHR_materials_variants | fastgltf::Extensions::KHR_node_visibility | fastgltf::Extensions::KHR_implicit_shapes | fastgltf::Extensions::KHR_physics_rigid_bodies | fastgltf::Extensions::KHR_audio_rigid_bodies | fastgltf::Extensions::KHR_animation_pointer | fastgltf::Extensions::KHR_gaussian_splatting;
    fastgltf::Parser parser{EnabledExtensions};
    if (extras_out) {
        parser.setUserPointer(extras_out);
        parser.setExtrasParseCallback(CollectExtras);
    }
    using fastgltf::Options;
    // Keep LoadExternalImages and GenerateMeshIndices off to preserve URIs and implicit indices through export.
    static constexpr auto ParseOptions = Options::AllowDouble | Options::LoadExternalBuffers;
    auto parsed = parser.loadGltf(gltf_file.get(), path.parent_path(), ParseOptions);
    if (parsed.error() != fastgltf::Error::None) {
        if (parsed.error() == fastgltf::Error::MissingExtensions) {
            // Reparse with every extension to recover extensionsRequired after fastgltf aborts.
            gltf_file.get().reset();
            fastgltf::Parser probe{fastgltf::Extensions(~0ULL)};
            if (auto probed = probe.loadGltf(gltf_file.get(), path.parent_path(), Options::AllowDouble);
                probed.error() == fastgltf::Error::None) {
                const auto enabled = fastgltf::stringifyExtensionBits(EnabledExtensions);
                std::string missing;
                for (const auto &req : probed.get().extensionsRequired) {
                    if (!std::ranges::any_of(enabled, [&](const auto &n) { return n == req; })) {
                        if (!missing.empty()) missing += ", ";
                        missing += req;
                    }
                }
                if (!missing.empty()) return std::unexpected{LoadError{.Message = std::format("Missing required extensions: {}", missing), .UnsupportedExtensions = true}};
            }
        }
        return std::unexpected{LoadError{.Message = std::format("Failed to parse glTF: {}", fastgltf::getErrorMessage(parsed.error())), .UnsupportedExtensions = parsed.error() == fastgltf::Error::MissingExtensions}};
    }

    auto &asset = parsed.get();
    if (auto decoded = DecodeMeshoptCompression(asset); !decoded) {
        return std::unexpected{LoadError{.Message = std::format("Failed to decode meshopt compression: {}", decoded.error())}};
    }
    return std::move(asset);
}

struct SourceMesh {
    std::vector<MeshSource> Parts; // The triangles, the lines, the points and each primitive with splats
    MeshSourceLayout Layout;
    std::vector<uint32_t> Materials;
    std::vector<std::vector<std::optional<uint32_t>>> Variants;
};

// Material indices include a trailing implicit default after all source materials.
std::expected<SourceMesh, std::string> ReadSourceMesh(const fastgltf::Asset &asset, uint32_t source_mesh_index) {
    const auto &source_mesh = asset.meshes[source_mesh_index];
    const auto primitive_count = uint32_t(source_mesh.primitives.size());
    const auto material_count = uint32_t(asset.materials.size()) + 1u;
    MeshSourceLayout layout{
        .AttributeFlags = std::vector<uint32_t>(primitive_count, 0u),
        .HasSourceIndices = std::vector<uint8_t>(primitive_count, 0u),
        .Index = source_mesh_index,
        .Name = std::string{source_mesh.name},
    };
    std::vector<uint32_t> materials(primitive_count, material_count - 1u);
    std::vector<std::vector<std::optional<uint32_t>>> variants(primitive_count);
    // Determine the vertex total before writing target-major morph deltas.
    uint32_t triangle_vertex_count = 0;
    for (const auto &primitive : source_mesh.primitives) {
        if (!IsTriangleType(primitive.type)) continue;
        if (const auto it = primitive.findAttribute("POSITION"); it != primitive.attributes.end()) triangle_vertex_count += asset.accessors[it->accessorIndex].count;
    }

    ::MeshData triangles, lines, points;
    std::vector<MeshSource> clouds;
    ::MeshAttributes triangle_attrs, line_attrs, point_attrs;
    std::optional<ArmatureDeformData> deform;
    std::optional<MorphTargetData> morph;
    std::vector<uint32_t> face_primitives, line_primitives, point_primitives;
    for (uint32_t primitive_index = 0; primitive_index < primitive_count; ++primitive_index) {
        const auto &primitive = source_mesh.primitives[primitive_index];
        if (const auto material_index = ToIndex(primitive.materialIndex, material_count)) materials[primitive_index] = *material_index;
        layout.HasSourceIndices[primitive_index] = primitive.indicesAccessor.has_value() ? 1u : 0u;
        auto &mappings = variants[primitive_index];
        if (!primitive.mappings.empty()) mappings.assign(asset.materialVariants.size(), std::nullopt);
        for (const auto &m : primitive.mappings) {
            if (m.variantIndex < mappings.size()) mappings[m.variantIndex] = ToIndex(m.materialIndex, material_count);
        }

        for (const auto &attribute : primitive.attributes) layout.AttributeFlags[primitive_index] |= AttributeFlagOf(attribute.name);
        if (IsTriangleType(primitive.type)) {
            const auto prev_face_count = triangles.FaceCount();
            if (auto appended = AppendPrimitive(asset, primitive, triangles, triangle_attrs, deform, morph, triangle_vertex_count); !appended) return std::unexpected{std::move(appended.error())};
            face_primitives.insert(face_primitives.end(), triangles.FaceCount() - prev_face_count, primitive_index);
            continue;
        }
        auto splats = ReadSplats(asset, primitive, source_mesh.name);
        if (!splats) return std::unexpected{std::move(splats.error())};
        if (*splats) {
            clouds.push_back(std::move(**splats));
            continue;
        }
        const bool is_points = primitive.type == fastgltf::PrimitiveType::Points;
        auto &data = is_points ? points : lines;
        auto &element_primitives = is_points ? point_primitives : line_primitives;
        const auto prev_vertex_count = data.Positions.size();
        if (auto appended = AppendNonTrianglePrimitive(asset, primitive, data, is_points ? point_attrs : line_attrs); !appended) return std::unexpected{std::move(appended.error())};
        element_primitives.insert(element_primitives.end(), data.Positions.size() - prev_vertex_count, primitive_index);
    }
    if (morph) {
        morph->DefaultWeights.assign(morph->TargetCount, 0.f);
        std::copy_n(source_mesh.weights.begin(), std::min(source_mesh.weights.size(), size_t(morph->TargetCount)), morph->DefaultWeights.begin());
    }

    SourceMesh out;
    const auto add_part = [&](::MeshData &data, ::MeshAttributes &attrs, std::vector<uint32_t> &element_primitives) -> MeshSource & {
        return out.Parts.emplace_back(MeshSource{.Data = std::move(data), .Attrs = std::move(attrs), .Primitives = {std::move(element_primitives), materials, layout.AttributeFlags}});
    };
    if (!triangles.Positions.empty() && triangles.FaceCount() > 0) {
        // Explicit shading attributes override normal-based reconstruction.
        const auto take = [&](std::string_view name) -> std::optional<std::vector<uint32_t>> {
            const auto found = std::ranges::find_if(triangle_attrs.Custom, [&](const CustomAttribute &a) { return a.Type == AttributeType::Vec2 && std::string_view{a.Name.data()} == name; });
            if (found == triangle_attrs.Custom.end()) return {};
            auto words = std::move(found->Words);
            triangle_attrs.Custom.erase(found);
            return words;
        };
        const auto sharpness = take(HeldSharpnessAttribute);
        const auto offsets = take(HeldNormalOffsetAttribute);
        if (sharpness) {
            const auto corners = std::span{triangles.FaceCorners};
            const auto value = [](const std::vector<uint32_t> &words, uint32_t vertex, uint32_t component) { return std::bit_cast<float>(words[size_t(vertex) * 2u + component]); };
            HeldShading shading{.FlatFaces = std::vector<uint8_t>(triangles.FaceCount()), .SharpEdges = std::vector<uint8_t>(corners.size())};
            for (uint32_t c = 0; c < corners.size(); ++c) {
                shading.FlatFaces[c / 3u] = value(*sharpness, corners[c], 0u) != 0.f;
                shading.SharpEdges[c] = value(*sharpness, corners[c], 1u) != 0.f;
            }
            if (offsets) shading.CornerNormals = corners | std::views::transform([&](uint32_t v) { return vec2{value(*offsets, v, 0u), value(*offsets, v, 1u)}; }) | std::ranges::to<std::vector>();
            triangle_attrs.Shading = std::move(shading);
            triangle_attrs.Normals.reset();
        }
        const bool any_normals = std::ranges::any_of(layout.AttributeFlags, [](uint32_t f) { return (f & MeshAttributeBit_Normal) != 0; });
        auto &part = add_part(triangles, triangle_attrs, face_primitives);
        part.Deform = std::move(deform);
        part.Morph = std::move(morph);
        part.Weld = true;
        part.KeepLooseVertices = false;
        part.FlatShaded = !any_normals;
    }
    if (!lines.Positions.empty()) add_part(lines, line_attrs, line_primitives);
    if (!points.Positions.empty()) add_part(points, point_attrs, point_primitives);
    out.Parts.append_range(clouds | std::views::as_rvalue);
    out.Layout = std::move(layout);
    out.Materials = std::move(materials);
    out.Variants = std::move(variants);
    return out;
}

std::vector<std::optional<uint32_t>> BuildNodeParentTable(const fastgltf::Asset &asset) {
    std::vector<std::optional<uint32_t>> parents(asset.nodes.size(), std::nullopt);
    for (uint32_t parent = 0; parent < asset.nodes.size(); ++parent) {
        for (const auto child_idx : asset.nodes[parent].children) {
            const auto child = ToIndex(child_idx, asset.nodes.size());
            if (child && !parents[*child]) parents[*child] = parent;
        }
    }
    return parents;
}

struct SceneTraversalData {
    std::vector<bool> InScene;
    std::vector<mat4> WorldTransforms;
};

SceneTraversalData TraverseSceneNodes(const fastgltf::Asset &asset, std::span<const Transform> local_transforms, uint32_t scene_index) {
    const auto nodes_count = asset.nodes.size();
    SceneTraversalData traversal{.InScene = std::vector(nodes_count, false), .WorldTransforms = std::vector(nodes_count, I4)};
    if (scene_index >= asset.scenes.size()) return traversal;

    const auto &scene = asset.scenes[scene_index];
    const auto traverse =
        [&](uint32_t node_index, const mat4 &parent_world, const auto &self) {
            if (node_index >= nodes_count) return;

            const auto &node = asset.nodes[node_index];
            const auto world = parent_world * ToMatrix(local_transforms[node_index]);
            traversal.InScene[node_index] = true;
            traversal.WorldTransforms[node_index] = world;
            for (const auto child_idx : node.children) {
                if (const auto child = ToIndex(child_idx, nodes_count)) self(*child, world, self);
            }
        };
    for (const auto root_idx : scene.nodeIndices) {
        if (const auto root = ToIndex(root_idx, nodes_count)) traverse(*root, I4, traverse);
    }

    return traversal;
}

std::optional<uint32_t> FindNearestMarkedAncestor(uint32_t node_index, std::span<const std::optional<uint32_t>> parents, auto &&marked) {
    auto parent = parents[node_index];
    while (parent) {
        if (marked(*parent)) return parent;
        parent = parents[*parent];
    }
    return {};
}

std::optional<uint32_t> ComputeCommonAncestor(std::span<const uint32_t> nodes, std::span<const std::optional<uint32_t>> parents) {
    if (nodes.empty()) return {};

    const auto build_root_path = [&](uint32_t node_index) {
        std::vector<uint32_t> path;
        path.emplace_back(node_index);
        while (parents[node_index]) {
            node_index = *parents[node_index];
            path.emplace_back(node_index);
        }
        std::ranges::reverse(path);
        return path;
    };

    auto common_path = build_root_path(nodes.front());
    for (uint32_t i = 1; i < nodes.size() && !common_path.empty(); ++i) {
        const auto path = build_root_path(nodes[i]);
        const auto common_count = std::min(common_path.size(), path.size());
        size_t prefix = 0;
        while (prefix < common_count && common_path[prefix] == path[prefix]) ++prefix;
        common_path.resize(prefix);
    }

    if (common_path.empty()) return {};
    return common_path.back();
}

std::expected<Transform, std::string> ComputeJointRestLocal(
    uint32_t armature_index,
    uint32_t joint_node_index,
    std::optional<uint32_t> parent_joint_node_index,
    std::optional<uint32_t> anchor_node_index,
    const std::vector<std::optional<uint32_t>> &parents,
    const std::vector<Transform> &local_transforms,
    const std::vector<std::optional<mat4>> &source_matrices
) {
    const auto rebased_parent_node_index = parent_joint_node_index ? parent_joint_node_index : anchor_node_index;
    // Use authored TRS for joints directly below their rebased parent.
    if (!rebased_parent_node_index || (parents[joint_node_index] == rebased_parent_node_index && !source_matrices[joint_node_index])) return local_transforms[joint_node_index];

    mat4 rebased_local{I4};
    auto current = joint_node_index;
    while (current != *rebased_parent_node_index) {
        rebased_local = ToMatrix(local_transforms[current]) * rebased_local;
        if (!parents[current]) {
            return std::unexpected{std::format("glTF armature {} bone node {} cannot be rebased to ancestor node {}.", armature_index, joint_node_index, *rebased_parent_node_index)};
        }
        current = *parents[current];
    }
    return ToTransform(rebased_local);
}

std::expected<std::vector<uint32_t>, std::string> BuildParentBeforeChildJointOrder(std::span<const uint32_t> source_joint_nodes, const std::unordered_map<uint32_t, std::optional<uint32_t>> &joint_parent_map, uint32_t armature_index) {
    std::vector<uint32_t> ordered;
    ordered.reserve(source_joint_nodes.size());

    std::unordered_map<uint32_t, uint8_t> state;
    state.reserve(source_joint_nodes.size());

    const auto emit_joint = [&](uint32_t joint_node_index, const auto &self) -> std::expected<void, std::string> {
        const auto current_state = state[joint_node_index];
        if (current_state == 2) return {};
        if (current_state == 1) return std::unexpected{std::format("glTF armature {} has a cycle in bone ancestry at node {}.", armature_index, joint_node_index)};

        state[joint_node_index] = 1;
        if (const auto it = joint_parent_map.find(joint_node_index);
            it != joint_parent_map.end() && it->second) {
            if (auto parent_result = self(*it->second, self); !parent_result) return parent_result;
        }

        state[joint_node_index] = 2;
        ordered.emplace_back(joint_node_index);
        return {};
    };

    for (const auto joint_node_index : source_joint_nodes) {
        if (auto result = emit_joint(joint_node_index, emit_joint); !result) return std::unexpected{std::move(result.error())};
    }

    return ordered;
}

std::vector<mat4> LoadInverseBindMatrices(const fastgltf::Asset &asset, const fastgltf::Skin &skin, uint32_t joint_count) {
    if (!skin.inverseBindMatrices) return {}; // glTF uses identity for every joint when omitted.
    std::vector<mat4> inverse_bind_matrices(joint_count, I4);
    if (*skin.inverseBindMatrices >= asset.accessors.size()) return inverse_bind_matrices;

    const auto &accessor = asset.accessors[*skin.inverseBindMatrices];
    if (accessor.type != fastgltf::AccessorType::Mat4 || accessor.count == 0) return inverse_bind_matrices;
    if (accessor.count <= joint_count) {
        fastgltf::copyFromAccessor<mat4>(asset, accessor, inverse_bind_matrices.data());
    } else {
        std::vector<mat4> ibm(accessor.count);
        fastgltf::copyFromAccessor<mat4>(asset, accessor, ibm.data());
        std::copy_n(ibm.begin(), joint_count, inverse_bind_matrices.begin());
    }
    return inverse_bind_matrices;
}

std::string MakeNodeName(const fastgltf::Asset &asset, uint32_t node_index, std::optional<uint32_t> source_mesh_index = {}) {
    const auto &node = asset.nodes[node_index];
    if (!node.name.empty()) return std::string{node.name};

    if (source_mesh_index && *source_mesh_index < asset.meshes.size()) {
        const auto &mesh_name = asset.meshes[*source_mesh_index].name;
        if (!mesh_name.empty()) return std::string{mesh_name};
    }

    return std::format("Node{}", node_index);
}
std::vector<Transform> ReadInstanceTransforms(const fastgltf::Asset &asset, const fastgltf::Node &node) {
    if (node.instancingAttributes.empty()) return {};

    const auto t_attr = node.findInstancingAttribute("TRANSLATION");
    const auto r_attr = node.findInstancingAttribute("ROTATION");
    const auto s_attr = node.findInstancingAttribute("SCALE");

    const uint32_t instance_count = t_attr != node.instancingAttributes.end() ? asset.accessors[t_attr->accessorIndex].count :
        r_attr != node.instancingAttributes.end()                             ? asset.accessors[r_attr->accessorIndex].count :
        s_attr != node.instancingAttributes.end()                             ? asset.accessors[s_attr->accessorIndex].count :
                                                                                0;
    if (instance_count == 0) return {};

    std::vector<Transform> transforms(instance_count);
    if (t_attr != node.instancingAttributes.end()) {
        const auto &accessor = asset.accessors[t_attr->accessorIndex];
        fastgltf::iterateAccessorWithIndex<vec3>(asset, accessor, [&](const vec3 &v, auto i) { transforms[i].P = v; });
    }
    if (r_attr != node.instancingAttributes.end()) {
        const auto &accessor = asset.accessors[r_attr->accessorIndex];
        fastgltf::iterateAccessorWithIndex<vec4>(asset, accessor, [&](const vec4 &v, auto i) {
            transforms[i].R = UnitRotation(std::bit_cast<quat>(v));
        });
    }
    if (s_attr != node.instancingAttributes.end()) {
        const auto &accessor = asset.accessors[s_attr->accessorIndex];
        fastgltf::iterateAccessorWithIndex<vec3>(asset, accessor, [&](const vec3 &v, auto i) { transforms[i].S = v; });
    }

    return transforms;
}

CameraOptics ConvertCamera(const fastgltf::Camera &cam) {
    if (const auto *p = std::get_if<fastgltf::Camera::Perspective>(&cam.camera))
        return {.Angular = true, .Lens = p->yfov, .Horizontal = p->aspectRatio.value_or(0.f), .NearClip = p->znear, .FarClip = p->zfar.value_or(INFINITY)};
    const auto &o = std::get<fastgltf::Camera::Orthographic>(cam.camera);
    return {.Parallel = 1, .Horizontal = o.xmag, .HalfHeight = o.ymag, .NearClip = o.znear, .FarClip = o.zfar};
}

SceneLight ConvertLight(const fastgltf::Light &light) {
    SceneLight pl{.Color = ToVec3(light.color), .Intensity = light.intensity};
    switch (light.type) {
        case fastgltf::LightType::Directional:
            pl.Type = LightType::Directional;
            break;
        case fastgltf::LightType::Point:
            pl.Type = LightType::Point;
            pl.Range = light.range ? *light.range : 0.f;
            break;
        case fastgltf::LightType::Spot: {
            const auto outer = light.outerConeAngle ? *light.outerConeAngle : std::numbers::pi_v<float> / 4.f;
            pl.Type = LightType::Spot;
            pl.Range = light.range ? *light.range : 0.f;
            pl.InnerConeAngle = std::clamp(light.innerConeAngle ? *light.innerConeAngle : 0.f, 0.f, outer);
            pl.OuterConeAngle = outer;
            break;
        }
    }
    return pl;
}

PrefilteredImageLight ConvertIBL(const fastgltf::ImageBasedLight &src_ibl, size_t index, std::span<const state::Entity> images) {
    PrefilteredImageLight ibl{
        .IrradianceCoefficients = std::bit_cast<std::array<vec3, 9>>(src_ibl.irradianceCoefficients),
        .SpecularImageSize = src_ibl.specularImageSize,
        .Name = src_ibl.name.empty() ? std::format("ImageBasedLight{}", index) : std::string{src_ibl.name},
    };
    ibl.SpecularImagesByMip.reserve(src_ibl.specularImages.size());
    for (const auto &mip : src_ibl.specularImages) {
        std::array<state::Entity, 6> faces;
        for (size_t face = 0; face < 6; ++face) faces[face] = mip[face] < images.size() ? images[mip[face]] : state::Null;
        ibl.SpecularImagesByMip.emplace_back(faces);
    }
    return ibl;
}

using NodeEntity = std::pair<uint32_t, state::Entity>;

SourceAssets ReadSourceAssets(const fastgltf::Asset &asset, ExtrasMap &&extras) {
    SourceAssets sa{
        .Copyright = asset.assetInfo.copyright,
        .Generator = asset.assetInfo.generator,
        .MinVersion = asset.assetInfo.minVersion ? asset.assetInfo.minVersion->asString() : std::string{},
        .AssetExtras = Minify(asset.assetInfo.extras),
        .AssetExtensions = Minify(asset.assetInfo.extensions),
        .ExtrasByEntity = std::move(extras),
    };
    sa.ExtensionsRequired.reserve(asset.extensionsRequired.size());
    for (const auto &e : asset.extensionsRequired) sa.ExtensionsRequired.emplace_back(e);
    return sa;
}

std::expected<std::vector<SourceImage>, std::string> ReadImages(const state::Registry &r, const fastgltf::Asset &asset, const std::filesystem::path &stored_path) {
    std::vector<SourceImage> images;
    images.reserve(asset.images.size());
    const auto source_dir = AbsoluteScenePath(stored_path).parent_path();
    for (uint32_t image_index = 0; image_index < asset.images.size(); ++image_index) {
        auto image = ReadImage(r, asset, image_index, source_dir);
        if (!image) return std::unexpected{std::move(image.error())};
        images.emplace_back(std::move(*image));
    }
    return images;
}
void ReadTextures(const fastgltf::Asset &asset, std::span<const state::Entity> images, SourceAssets &sa) {
    sa.Samplers.reserve(asset.samplers.size());
    for (const auto &sampler : asset.samplers) {
        sa.Samplers.emplace_back(SourceSampler{
            .MagFilter = ToFilter(sampler.magFilter),
            .MinFilter = ToFilter(sampler.minFilter),
            .WrapS = ToWrap(sampler.wrapS),
            .WrapT = ToWrap(sampler.wrapT),
            .Name = std::string{sampler.name},
        });
    }
    sa.Textures.reserve(asset.textures.size());
    for (const auto &texture : asset.textures) {
        // The core source comes first, then the extension sources.
        std::vector<state::Entity> texture_images;
        for (const auto &index : {texture.imageIndex, texture.webpImageIndex, texture.basisuImageIndex, texture.ddsImageIndex}) {
            if (const auto image = ToIndex(index, images.size())) texture_images.push_back(images[*image]);
        }
        sa.Textures.emplace_back(SourceTexture{
            .Sampler = ToIndex(texture.samplerIndex, asset.samplers.size()),
            .Images = std::move(texture_images),
            .Name = std::string{texture.name},
        });
    }
}

// Texture slots contain glTF texture indices until ImportMaterials maps them to bindless slots.
struct SourceMaterials {
    std::vector<PBRMaterial> Materials;
    std::vector<MaterialSourceMeta> Metas;
};

SourceMaterials ReadMaterials(const fastgltf::Asset &asset) {
    SourceMaterials out;
    out.Materials.reserve(asset.materials.size() + 1u);
    out.Metas.reserve(asset.materials.size() + 1u);
    for (const auto &material : asset.materials) {
        MaterialSourceMeta meta{.NameWasEmpty = material.name.empty()};
        PBRMaterial pbr{
            .BaseColorFactor = ToVec4(material.pbrData.baseColorFactor),
            .BaseColorTexture = ToTextureIndex(material.pbrData.baseColorTexture, asset, &meta.BaseSlotMeta[0]),
            .MetallicFactor = material.pbrData.metallicFactor,
            .RoughnessFactor = material.pbrData.roughnessFactor,
            .NormalScale = vec2{material.normalTexture ? material.normalTexture->scale : 1.f},
            .NormalTexture = ToTextureIndex(material.normalTexture, asset, &meta.BaseSlotMeta[2]),
            .OcclusionStrength = material.occlusionTexture ? material.occlusionTexture->strength : 1.f,
            .EmissiveFactor = ToVec3(material.emissiveFactor),
            .EmissiveTexture = ToTextureIndex(material.emissiveTexture, asset, &meta.BaseSlotMeta[4]),
            .AlphaMode = ToAlphaMode(material.alphaMode),
            .AlphaCutoff = material.alphaCutoff,
            .DoubleSided = material.doubleSided ? 1u : 0u,
            .Unlit = material.unlit ? 1u : 0u,
        };
        // Default scalar channels match glTF.
        pbr.RoughnessTexture.Texture = ToTextureIndex(material.pbrData.metallicRoughnessTexture, asset, &meta.BaseSlotMeta[1]);
        pbr.OcclusionTexture.Texture = ToTextureIndex(material.occlusionTexture, asset, &meta.BaseSlotMeta[3]);
        for (const auto &scalar : MaterialScalarExtensions) {
            if (const auto &value = material.*scalar.Theirs) {
                pbr.*scalar.Ours = *value;
                meta.ExtensionPresence |= scalar.Bit;
            }
        }
        ForEachMaterialExtension([&](const auto &extension) {
            const auto &theirs = material.*extension.Theirs;
            if (!theirs) return;
            meta.ExtensionPresence |= extension.Bit;
            ForEachMaterialField(extension, [&](const auto &field) { ReadField(pbr.*extension.Ours, *theirs, field, asset); });
        });
        for (uint32_t s = 0; s < MTS_Count; ++s) meta.TextureSlots[s] = MaterialTextureSlots[s].Get(pbr).Slot;
        out.Metas.emplace_back(std::move(meta));
        out.Materials.emplace_back(std::move(pbr));
    }
    out.Materials.emplace_back();
    out.Metas.emplace_back(MaterialSourceMeta{.ImplicitDefault = true});
    return out;
}

struct NodePlan {
    std::vector<std::optional<uint32_t>> Parents;
    std::vector<std::optional<uint32_t>> Siblings;
    std::vector<Transform> LocalTransforms;
    std::vector<std::optional<mat4>> SourceMatrices;
    // Visit the default scene first to preserve its placement of shared nodes.
    std::vector<bool> InScene;
    std::vector<mat4> WorldTransforms;
    std::vector<std::vector<bool>> SceneReach;
    std::vector<bool> UsedSkin, IsBone;
    std::vector<bool> IsObjectEmitted;
    std::vector<std::optional<uint32_t>> NearestObjectAncestor;
    // Armature-root node per skin, or empty for the scene root.
    std::vector<std::optional<uint32_t>> SkinArmaNode;
    std::vector<std::vector<uint32_t>> SkinJointNodes;
};

NodePlan PlanNodes(const fastgltf::Asset &asset, uint32_t scene_index) {
    const auto node_count = asset.nodes.size();
    NodePlan plan{
        .Parents = BuildNodeParentTable(asset),
        .Siblings = std::vector<std::optional<uint32_t>>(node_count),
        .LocalTransforms = std::vector<Transform>(node_count),
        .SourceMatrices = std::vector<std::optional<mat4>>(node_count),
        .InScene = std::vector(node_count, false),
        .WorldTransforms = std::vector(node_count, I4),
        .SceneReach = std::vector<std::vector<bool>>(asset.scenes.size()),
        .UsedSkin = std::vector(asset.skins.size(), false),
        .IsBone = std::vector(node_count, false),
        .IsObjectEmitted = std::vector(node_count, false),
        .NearestObjectAncestor = std::vector<std::optional<uint32_t>>(node_count),
        .SkinArmaNode = std::vector<std::optional<uint32_t>>(asset.skins.size()),
        .SkinJointNodes = std::vector<std::vector<uint32_t>>(asset.skins.size()),
    };
    for (uint32_t parent = 0; parent < node_count; ++parent) {
        uint32_t sibling = 0;
        for (const auto child_raw : asset.nodes[parent].children) {
            const auto child = ToIndex(child_raw, node_count);
            if (!child) continue;
            if (plan.Parents[*child] == parent && !plan.Siblings[*child]) plan.Siblings[*child] = sibling;
            ++sibling;
        }
    }
    for (uint32_t node_index = 0; node_index < node_count; ++node_index) {
        const auto &fg_transform = asset.nodes[node_index].transform;
        if (std::holds_alternative<fastgltf::TRS>(fg_transform)) {
            plan.LocalTransforms[node_index] = TrsToTransform(std::get<fastgltf::TRS>(fg_transform));
        } else {
            const auto &fm = std::get<fastgltf::math::fmat4x4>(fg_transform);
            plan.SourceMatrices[node_index] = std::bit_cast<mat4>(fm);

            fastgltf::math::fvec3 scale, translation;
            fastgltf::math::fquat rotation;
            fastgltf::math::decomposeTransformMatrix(fm, scale, rotation, translation);
            plan.LocalTransforms[node_index] = Transform{ToVec3(translation), Normalize(ToQuat(rotation)), ToVec3(scale)};
        }
    }
    const auto merge_scene = [&](uint32_t si) {
        auto t = TraverseSceneNodes(asset, plan.LocalTransforms, si);
        for (uint32_t i = 0; i < node_count; ++i) {
            if (t.InScene[i] && !plan.InScene[i]) {
                plan.InScene[i] = true;
                plan.WorldTransforms[i] = t.WorldTransforms[i];
            }
        }
        plan.SceneReach[si] = std::move(t.InScene);
    };
    merge_scene(scene_index);
    for (uint32_t s = 0; s < asset.scenes.size(); ++s) {
        if (s != scene_index) merge_scene(s);
    }

    for (uint32_t node_index = 0; node_index < node_count; ++node_index) {
        if (!plan.InScene[node_index]) continue;
        if (const auto skin_index = ToIndex(asset.nodes[node_index].skinIndex, asset.skins.size())) plan.UsedSkin[*skin_index] = true;
    }

    std::vector<bool> node_carries_payload(node_count, false);
    for (uint32_t node_index = 0; node_index < node_count; ++node_index) {
        const auto &node = asset.nodes[node_index];
        node_carries_payload[node_index] = ToIndex(node.meshIndex, asset.meshes.size()).has_value() ||
            ToIndex(node.cameraIndex, asset.cameras.size()).has_value() ||
            ToIndex(node.lightIndex, asset.lights.size()).has_value() ||
            bool(node.physicsRigidBody) || !node.instancingAttributes.empty();
    }
    std::vector<std::optional<uint32_t>> skin_lca(asset.skins.size());
    for (uint32_t skin_index = 0; skin_index < asset.skins.size(); ++skin_index) {
        if (!plan.UsedSkin[skin_index]) continue;
        const auto &skin = asset.skins[skin_index];
        auto &joint_nodes = plan.SkinJointNodes[skin_index];
        std::unordered_set<uint32_t> seen;
        for (const auto joint_idx : skin.joints) {
            if (const auto joint = ToIndex(joint_idx, node_count); joint && seen.emplace(*joint).second) joint_nodes.emplace_back(*joint);
        }
        if (joint_nodes.empty()) continue;
        auto lca_candidates = joint_nodes;
        if (const auto skel = ToIndex(skin.skeleton, node_count)) lca_candidates.emplace_back(*skel);
        skin_lca[skin_index] = ComputeCommonAncestor(lca_candidates, plan.Parents);
        for (const auto joint : joint_nodes) plan.IsBone[joint] = true;
    }
    for (bool changed = true; changed;) {
        changed = false;
        for (uint32_t skin_index = 0; skin_index < asset.skins.size(); ++skin_index) {
            if (plan.SkinJointNodes[skin_index].empty()) continue;
            auto arma = skin_lca[skin_index];
            while (arma && plan.IsBone[*arma]) arma = plan.Parents[*arma];
            plan.SkinArmaNode[skin_index] = arma;
            for (const auto joint : plan.SkinJointNodes[skin_index]) {
                for (std::optional<uint32_t> cur = joint; cur && cur != arma; cur = plan.Parents[*cur]) {
                    if (!plan.IsBone[*cur] && !node_carries_payload[*cur]) {
                        plan.IsBone[*cur] = true;
                        changed = true;
                    }
                }
            }
        }
    }

    for (uint32_t node_index = 0; node_index < node_count; ++node_index) {
        const bool has_mesh = ToIndex(asset.nodes[node_index].meshIndex, asset.meshes.size()).has_value();
        plan.IsObjectEmitted[node_index] = plan.InScene[node_index] && (has_mesh || !plan.IsBone[node_index]);
    }
    for (uint32_t node_index = 0; node_index < node_count; ++node_index) {
        plan.NearestObjectAncestor[node_index] = FindNearestMarkedAncestor(node_index, plan.Parents, [&](uint32_t n) { return plan.IsObjectEmitted[n]; });
    }
    return plan;
}

GltfNode SourceGltfNode(const NodePlan &plan, uint32_t node_index) {
    return {.Index = node_index, .Parent = plan.Parents[node_index], .Sibling = plan.Siblings[node_index], .Matrix = plan.SourceMatrices[node_index]};
}

struct ArmaturePlan {
    std::optional<uint32_t> ArmaNode;
    std::vector<uint32_t> SkinIndices;
    // Parent before child, with each bone's parent bone and rest transform at the same position.
    std::vector<uint32_t> BoneNodes;
    std::vector<std::optional<uint32_t>> BoneParents;
    std::vector<Transform> RestLocals;
};

std::expected<std::vector<ArmaturePlan>, std::string> PlanArmatures(const fastgltf::Asset &asset, const NodePlan &plan, std::span<const SourceMesh> source_meshes, const std::filesystem::path &source_path) {
    std::vector<ArmaturePlan> groups;
    // Group index per armature-root node, keyed by the node count for the scene root.
    const auto node_count = uint32_t(asset.nodes.size());
    std::unordered_map<uint32_t, uint32_t> group_by_root;
    for (uint32_t skin_index = 0; skin_index < asset.skins.size(); ++skin_index) {
        if (!plan.UsedSkin[skin_index] || plan.SkinJointNodes[skin_index].empty()) continue;
        const auto arma_node = plan.SkinArmaNode[skin_index];
        const auto [it, inserted] = group_by_root.try_emplace(arma_node.value_or(node_count), uint32_t(groups.size()));
        if (inserted) groups.emplace_back(ArmaturePlan{.ArmaNode = arma_node});
        groups[it->second].SkinIndices.emplace_back(skin_index);
    }
    std::vector<bool> skin_has_object(asset.skins.size(), false);
    for (uint32_t node_index = 0; node_index < asset.nodes.size(); ++node_index) {
        if (!plan.IsObjectEmitted[node_index]) continue;
        const auto &node = asset.nodes[node_index];
        const auto mesh_index = ToIndex(node.meshIndex, asset.meshes.size());
        if (const auto skin_index = ToIndex(node.skinIndex, asset.skins.size()); skin_index && mesh_index && !source_meshes[*mesh_index].Parts.empty()) skin_has_object[*skin_index] = true;
    }
    std::vector<uint32_t> group_stamp(node_count, 0u);
    for (uint32_t group_index = 0; group_index < groups.size(); ++group_index) {
        auto &group = groups[group_index];
        const auto arma_node = group.ArmaNode;
        const auto stamp = group_index + 1u;
        const auto in_group = [&](uint32_t node) { return group_stamp[node] == stamp; };
        if (arma_node && !plan.InScene[*arma_node]) {
            return std::unexpected{std::format("glTF import failed for '{}': skin {} armature root node {} is not in the imported scene.", source_path.string(), group.SkinIndices.front(), *arma_node)};
        }
        for (const auto skin_index : group.SkinIndices) {
            if (!skin_has_object[skin_index]) return std::unexpected{std::format("glTF import failed '{}': skin {} is used but no mesh object was created for skin binding.", source_path.string(), skin_index)};
        }

        std::vector<uint32_t> source_bone_nodes;
        for (const auto skin_index : group.SkinIndices) {
            for (const auto joint : plan.SkinJointNodes[skin_index]) {
                for (std::optional<uint32_t> cur = joint; cur && cur != arma_node; cur = plan.Parents[*cur]) {
                    if (!plan.IsBone[*cur]) continue;
                    if (in_group(*cur)) break;
                    group_stamp[*cur] = stamp;
                    source_bone_nodes.emplace_back(*cur);
                }
            }
        }
        std::unordered_map<uint32_t, std::optional<uint32_t>> bone_parent_map;
        bone_parent_map.reserve(source_bone_nodes.size());
        for (const auto node : source_bone_nodes) bone_parent_map.emplace(node, FindNearestMarkedAncestor(node, plan.Parents, in_group));

        auto ordered = BuildParentBeforeChildJointOrder(source_bone_nodes, bone_parent_map, group_index);
        if (!ordered) return std::unexpected{std::move(ordered.error())};
        group.BoneNodes = std::move(*ordered);
        group.BoneParents.reserve(group.BoneNodes.size());
        group.RestLocals.reserve(group.BoneNodes.size());
        for (const auto node : group.BoneNodes) {
            const auto parent_node = bone_parent_map.at(node);
            auto rest_local = ComputeJointRestLocal(group_index, node, parent_node, arma_node, plan.Parents, plan.LocalTransforms, plan.SourceMatrices);
            if (!rest_local) return std::unexpected{std::move(rest_local.error())};
            group.BoneParents.emplace_back(parent_node);
            group.RestLocals.emplace_back(*rest_local);
        }
    }
    return groups;
}

struct PhysicsResources {
    std::vector<state::Entity> Materials, JointDescriptions;
};

PhysicsResources ImportPhysicsResources(state::Registry &r, const fastgltf::Asset &asset) {
    PhysicsResources out;
    out.Materials.reserve(asset.physicsMaterials.size());
    for (uint32_t i = 0; i < asset.physicsMaterials.size(); ++i) {
        const auto &src = asset.physicsMaterials[i];
        const auto e = r.create();
        r.emplace<PhysicsMaterial>(e, PhysicsMaterial{.StaticFriction = src.staticFriction, .DynamicFriction = src.dynamicFriction, .Restitution = src.restitution, .FrictionCombine = ToCombineMode(src.frictionCombine), .RestitutionCombine = ToCombineMode(src.restitutionCombine)});
        r.emplace<SourceIndex>(e, i);
        out.Materials.emplace_back(e);
    }
    out.JointDescriptions.reserve(asset.physicsJoints.size());
    for (uint32_t i = 0; i < asset.physicsJoints.size(); ++i) {
        const auto &src = asset.physicsJoints[i];
        JointDescription def;
        for (const auto &lim : src.limits) {
            def.Limits.emplace_back(PhysicsJointLimit{
                .LinearAxes = {lim.linearAxes.begin(), lim.linearAxes.end()},
                .AngularAxes = {lim.angularAxes.begin(), lim.angularAxes.end()},
                .Min = lim.min ? std::optional{float(*lim.min)} : std::nullopt,
                .Max = lim.max ? std::optional{float(*lim.max)} : std::nullopt,
                .Stiffness = lim.stiffness ? std::optional{float(*lim.stiffness)} : std::nullopt,
                .Damping = float(lim.damping),
            });
        }
        for (const auto &drv : src.drives) {
            // The KHR maxForce default is FLT_MAX despite fastgltf's zero initialization.
            def.Drives.emplace_back(PhysicsJointDrive{
                .Type = drv.type == fastgltf::DriveType::Angular ? PhysicsDriveType::Angular : PhysicsDriveType::Linear,
                .Mode = drv.mode == fastgltf::DriveMode::Acceleration ? PhysicsDriveMode::Acceleration : PhysicsDriveMode::Force,
                .Axis = drv.axis,
                .MaxForce = drv.maxForce > 0 ? float(drv.maxForce) : std::numeric_limits<float>::max(),
                .PositionTarget = float(drv.positionTarget),
                .VelocityTarget = float(drv.velocityTarget),
                .Stiffness = float(drv.stiffness),
                .Damping = float(drv.damping),
            });
        }
        const auto e = r.create();
        r.emplace<JointDescription>(e, std::move(def));
        r.emplace<SourceIndex>(e, i);
        out.JointDescriptions.emplace_back(e);
    }
    return out;
}

struct ImportedMaterials {
    // Append the implicit default after all source materials.
    std::vector<uint32_t> IndexByGltfMaterial;
    std::vector<state::Entity> EntityByGltfMaterial;
};

ImportedMaterials ImportMaterials(state::Registry &r, const fastgltf::Asset &asset, const SourceAssets &sa, std::span<const PBRMaterial> source_materials, std::span<const MaterialSourceMeta> metas) {
    ImportedMaterials out;
    const auto read_texture = [&](::TextureInfo &read, bool srgb) {
        const auto texture = read.Slot;
        read.Slot = InvalidSlot;
        if (texture >= sa.Textures.size() || sa.Textures[texture].Images.empty()) return;
        const auto &source = sa.Textures[texture];
        read.Slot = r.get<const Image>(source.Images.front()).Slot;
        read.Sampling = PackSampling(SamplingOf(source.Sampler ? &sa.Samplers[*source.Sampler] : nullptr, srgb));
    };

    out.IndexByGltfMaterial.reserve(source_materials.size());
    out.EntityByGltfMaterial.reserve(source_materials.size());
    auto &records = r.Resources.get<MaterialRecords>();
    records.Reserve((records.Count<PBRMaterial>() + source_materials.size()) * sizeof(PBRMaterial));
    for (uint32_t material_index = 0; material_index < source_materials.size(); ++material_index) {
        const auto src_name = material_index < asset.materials.size() ? std::string_view(asset.materials[material_index].name) : std::string_view{"DefaultMaterial"};
        const auto material_name = src_name.empty() ? std::format("Material{}", material_index) : std::string{src_name};
        auto gpu_material = source_materials[material_index];
        for (const auto &slot : MaterialTextureSlots) {
            auto &tex = slot.Get(gpu_material);
            if (tex.Slot == InvalidSlot) continue;
            tex.TexCoord = uint16_t(InternTextureUv(r, UvSetName(tex.TexCoord)));
            read_texture(tex, slot.Srgb);
        }
        UnpackGltfSlots(gpu_material);
        const auto entity = AddMaterial(r, gpu_material, material_name);
        r.emplace<MaterialSourceMeta>(entity, metas[material_index]);
        out.EntityByGltfMaterial.emplace_back(entity);
        out.IndexByGltfMaterial.emplace_back(r.get<const Material>(entity).Index);
    }
    return out;
}

// The entities of each source mesh's parts.
using MeshEntities = std::vector<std::vector<state::Entity>>;

MeshEntities ImportMeshes(state::Registry &r, std::span<SourceMesh> source_meshes, const ImportedMaterials &imported) {
    const auto source = [&](uint32_t i) { return std::min(size_t(i), imported.IndexByGltfMaterial.size() - 1u); };
    std::vector<MeshSource> sources;
    for (auto &mesh : source_meshes) {
        const auto records = mesh.Materials | std::views::transform([&](uint32_t m) { return imported.IndexByGltfMaterial[source(m)]; }) | std::ranges::to<std::vector>();
        for (auto &part : mesh.Parts) {
            // Splats ignore the primitive's material.
            if (part.Attrs.PointData.empty()) part.Primitives.MaterialIndices = records;
            sources.push_back(std::move(part));
        }
    }

    auto created = CreateMeshes(r, sources);
    MeshEntities entities(source_meshes.size());
    for (uint32_t mi = 0, part = 0; mi < source_meshes.size(); ++mi) {
        const auto &mesh = source_meshes[mi];
        MaterialVariantMappings mappings;
        for (const auto material : mesh.Materials) mappings.DefaultMaterials.push_back(imported.EntityByGltfMaterial[source(material)]);
        bool mapped = false;
        for (const auto &variants : mesh.Variants) {
            auto &mapping = mappings.Mappings.emplace_back();
            for (const auto &m : variants) mapping.emplace_back(m ? std::optional{imported.EntityByGltfMaterial[source(*m)]} : std::nullopt);
            mapped |= std::ranges::any_of(variants, [](const auto &m) { return m.has_value(); });
        }
        for (const auto end = part + mesh.Parts.size(); part < end; ++part) {
            const auto e = entities[mi].emplace_back(AddMeshData(r, created[part].StoreId));
            if (!created[part].AuthoredCornerNormals.empty() || sources[part].Attrs.Shading) r.emplace<AuthoredCornerNormals>(e, std::move(created[part].AuthoredCornerNormals), std::move(created[part].HeldCornerNormals));
            // Read tangent deltas after welding compacts the mesh.
            r.emplace<MeshSourceLayout>(e, mesh.Layout).MorphTangentDeltas = std::move(created[part].MorphTangentDeltas);
            if (mapped && sources[part].Attrs.PointData.empty()) r.emplace<MaterialVariantMappings>(e, mappings);
        }
    }
    return entities;
}

struct ImportedObjects {
    // Use node order with one object per EXT_mesh_gpu_instancing instance.
    std::vector<NodeEntity> Entities;
    std::vector<NodeEntity> Stubs;
    state::Entity FirstCamera{state::Null};

    std::span<const NodeEntity> OfNode(uint32_t node_index) const { return std::ranges::equal_range(Entities, node_index, {}, &NodeEntity::first); }
    state::Entity Of(uint32_t node_index) const {
        const auto entities = OfNode(node_index);
        return entities.empty() ? state::Null : entities.back().second;
    }
};

ImportedObjects ImportObjects(state::Registry &r, const fastgltf::Asset &asset, const NodePlan &plan, const MeshEntities &mesh_entities, uint32_t scene_index) {
    const auto emitted_count = size_t(std::ranges::count(plan.IsObjectEmitted, true));
    ImportedObjects objects;
    objects.Entities.reserve(emitted_count);
    ReserveEntityNames(r, emitted_count);
    std::vector<bool> instanced(asset.nodes.size(), false);
    const auto first_part = [&](std::optional<uint32_t> mesh) { return mesh && !mesh_entities[*mesh].empty() ? mesh_entities[*mesh].front() : state::Null; };
    for (uint32_t node_index = 0; node_index < asset.nodes.size(); ++node_index) {
        if (!plan.IsObjectEmitted[node_index]) continue;
        const auto &source_node = asset.nodes[node_index];
        const auto mesh_index = ToIndex(source_node.meshIndex, asset.meshes.size());
        const auto camera_index = ToIndex(source_node.cameraIndex, asset.cameras.size());
        const auto light_index = ToIndex(source_node.lightIndex, asset.lights.size());
        const auto primary_mesh = first_part(mesh_index);
        const auto instance_transforms = mesh_index ? ReadInstanceTransforms(asset, source_node) : std::vector<Transform>{};
        instanced[node_index] = !instance_transforms.empty();
        const auto base_name = MakeNodeName(asset, node_index, mesh_index);
        const std::string_view raw_name{source_node.name};
        const uint32_t count = instanced[node_index] ? uint32_t(instance_transforms.size()) : 1u;
        for (uint32_t i = 0; i < count; ++i) {
            auto name = instanced[node_index] ? std::format("{}.{}", base_name, i) : base_name;
            const auto transform = instanced[node_index] ? ToTransform(plan.WorldTransforms[node_index] * ToMatrix(instance_transforms[i])) : plan.LocalTransforms[node_index];
            auto node = SourceGltfNode(plan, node_index);
            state::Entity e = state::Null;
            if (primary_mesh != state::Null) {
                const MeshObjectCreateInfo info{.Name = std::move(name), .Transform = transform, .Select = MeshObjectCreateInfo::SelectBehavior::None, .Visible = true};
                e = ::AddMeshObject(r, primary_mesh, info);
                for (const auto extra : mesh_entities[*mesh_index] | std::views::drop(1)) {
                    const auto extra_object = ::AddMeshObject(r, extra, {.Name = info.Name, .Transform = Transform{}, .Select = MeshObjectCreateInfo::SelectBehavior::None, .Visible = true});
                    SetParent(r, extra_object, e);
                }
            } else if (!mesh_index && camera_index) {
                const auto &cam = asset.cameras[*camera_index];
                e = ::AddCamera(r, {.Name = std::move(name), .Transform = transform, .Select = MeshObjectCreateInfo::SelectBehavior::None}, ConvertCamera(cam));
                node.Camera = *camera_index;
                node.CameraName = cam.name;
                if (objects.FirstCamera == state::Null && plan.SceneReach[scene_index][node_index]) objects.FirstCamera = e;
            } else if (!mesh_index && light_index) {
                const auto &light = asset.lights[*light_index];
                e = ::AddLight(r, {.Name = std::move(name), .Transform = transform, .Select = MeshObjectCreateInfo::SelectBehavior::None}, ConvertLight(light));
                node.Light = *light_index;
                node.LightName = light.name;
            } else {
                e = ::AddEmpty(r, {.Name = std::move(name), .Transform = transform, .Select = MeshObjectCreateInfo::SelectBehavior::None});
            }
            if (raw_name.empty()) node.EmptyName = true;
            else if (const auto *n = r.try_get<const Name>(e); n && n->Value != raw_name) node.Name = raw_name;
            r.emplace<GltfNode>(e, std::move(node));
            objects.Entities.emplace_back(node_index, e);
        }
    }

    // Link each node once in scene and child order at its first occurrence.
    std::vector<bool> linked(asset.nodes.size(), false);
    const auto link = [&](this const auto &self, uint32_t node_index) -> void {
        if (linked[node_index]) return;
        linked[node_index] = true;
        if (plan.IsObjectEmitted[node_index]) {
            const auto parent = instanced[node_index] ? std::nullopt : plan.NearestObjectAncestor[node_index];
            const auto parent_entity = parent ? objects.Of(*parent) : state::Null;
            for (const auto &[_, e] : objects.OfNode(node_index)) SetParent(r, e, parent_entity);
        }
        for (const auto child_raw : asset.nodes[node_index].children) {
            if (const auto child = ToIndex(child_raw, asset.nodes.size()); child && plan.Parents[*child] == node_index) self(*child);
        }
    };
    for (const auto &scene : asset.scenes) {
        for (const auto root_raw : scene.nodeIndices) {
            if (const auto root = ToIndex(root_raw, asset.nodes.size())) link(*root);
        }
    }

    for (uint32_t node_index = 0; node_index < asset.nodes.size(); ++node_index) {
        if (plan.InScene[node_index]) continue;
        const auto &source_node = asset.nodes[node_index];
        const auto e = r.create();
        auto node = SourceGltfNode(plan, node_index);
        r.emplace<Transform>(e, plan.LocalTransforms[node_index]);
        if (const auto mesh = first_part(ToIndex(source_node.meshIndex, asset.meshes.size())); mesh != state::Null) r.emplace<ObjectGeometry>(e, mesh);
        if (source_node.name.empty()) {
            node.EmptyName = true;
        } else {
            const std::string raw_name{source_node.name};
            const auto &name = EmplaceUniqueName(r, e, raw_name);
            if (name.Value != raw_name) node.Name = raw_name;
        }
        r.emplace<GltfNode>(e, std::move(node));
        objects.Stubs.emplace_back(node_index, e);
    }
    return objects;
}

PhysicsShape ToPhysicsShape(const fastgltf::Asset &asset, const fastgltf::Geometry &geom) {
    if (geom.shape && *geom.shape < asset.shapes.size()) {
        return std::visit(
            overloaded{
                [](const fastgltf::BoxShape &s) -> PhysicsShape { return physics::Box{ToVec3(s.size)}; },
                [](const fastgltf::SphereShape &s) -> PhysicsShape { return physics::Sphere{s.radius}; },
                [](const fastgltf::CapsuleShape &s) -> PhysicsShape { return physics::Capsule{std::max(float(s.height), physics::MinShapeHeight), s.radiusTop, s.radiusBottom}; },
                [](const fastgltf::CylinderShape &s) -> PhysicsShape { return physics::Cylinder{std::max(float(s.height), physics::MinShapeHeight), s.radiusTop, s.radiusBottom}; },
                [](const fastgltf::PlaneShape &s) -> PhysicsShape { return physics::Plane{s.sizeX > 0 ? std::optional{float(s.sizeX)} : std::nullopt, s.sizeZ > 0 ? std::optional{float(s.sizeZ)} : std::nullopt, s.doubleSided}; },
            },
            asset.shapes[*geom.shape].data
        );
    }
    if (geom.convexHull) return physics::ConvexHull{};
    return physics::TriangleMesh{};
}

void ImportNodePhysics(state::Registry &r, const fastgltf::Asset &asset, const ImportedObjects &objects, const MeshEntities &mesh_entities, const PhysicsResources &resources) {
    std::unordered_map<std::string, state::Entity> system_entity_by_name;
    const auto resolve_systems = [&](const auto &names) {
        std::vector<state::Entity> out;
        out.reserve(names.size());
        for (const auto &n : names) {
            std::string key{n};
            auto [it, inserted] = system_entity_by_name.try_emplace(std::move(key), state::Null);
            if (inserted) {
                it->second = r.create();
                r.emplace<CollisionSystem>(it->second, CollisionSystem{.Name = it->first});
            }
            out.emplace_back(it->second);
        }
        return out;
    };
    std::vector<state::Entity> filter_entities;
    filter_entities.reserve(asset.collisionFilters.size());
    for (uint32_t i = 0; i < asset.collisionFilters.size(); ++i) {
        const auto &src = asset.collisionFilters[i];
        // Prefer collideWith when both mutually exclusive lists appear.
        auto [mode, collide_systems] = [&]() -> std::pair<CollideMode, std::vector<state::Entity>> {
            if (!src.collideWithSystems.empty()) return {CollideMode::Allowlist, resolve_systems(src.collideWithSystems)};
            if (!src.notCollideWithSystems.empty()) return {CollideMode::Blocklist, resolve_systems(src.notCollideWithSystems)};
            return {CollideMode::All, {}};
        }();
        const auto e = r.create();
        r.emplace<CollisionFilter>(e, CollisionFilter{.Systems = resolve_systems(src.collisionSystems), .Mode = mode, .CollideSystems = std::move(collide_systems)});
        r.emplace<SourceIndex>(e, i);
        filter_entities.emplace_back(e);
    }
    const auto resolve_material = [&](const fastgltf::optional<size_t> &index) {
        const auto i = ToIndex(index, resources.Materials.size());
        return i ? resources.Materials[*i] : state::Null;
    };
    const auto resolve_filter = [&](const fastgltf::optional<size_t> &index) {
        const auto i = ToIndex(index, filter_entities.size());
        return i ? filter_entities[*i] : state::Null;
    };
    const auto triangles_of = [&](const fastgltf::optional<size_t> &mesh) {
        const auto i = ToIndex(mesh, asset.meshes.size());
        return i && !mesh_entities[*i].empty() && RecordOf(r, mesh_entities[*i].front()).FaceData.Count ? mesh_entities[*i].front() : state::Null;
    };

    for (uint32_t node_index = 0; node_index < asset.nodes.size(); ++node_index) {
        const auto &rb = asset.nodes[node_index].physicsRigidBody;
        const auto entity = objects.Of(node_index);
        if (!rb || entity == state::Null) continue;

        if (rb->collider) {
            const auto shape = ToPhysicsShape(asset, rb->collider->geometry);
            const auto collider_mesh_entity = [&]() -> state::Entity {
                if (!IsMeshBackedShape(shape)) return state::Null;
                if (const auto geometry_mesh = triangles_of(rb->collider->geometry.mesh); geometry_mesh != state::Null) return geometry_mesh;
                if (const auto *geometry = r.try_get<const ObjectGeometry>(entity)) return geometry->Entity;
                return state::Null;
            }();
            r.emplace<ColliderShape>(entity, ColliderShape{.Shape = shape, .MeshEntity = collider_mesh_entity});
            r.emplace<ColliderPolicy>(entity, ColliderPolicy{.AutoFitDims = false, .LockedKind = true});
            const auto material = resolve_material(rb->collider->physicsMaterial), filter = resolve_filter(rb->collider->collisionFilter);
            if (material != state::Null || filter != state::Null) r.replace<ColliderMaterial>(entity, ColliderMaterial{.PhysicsMaterialEntity = material, .CollisionFilterEntity = filter});
        }
        if (rb->motion) {
            const auto &m = *rb->motion;
            const auto com = ToVec3(m.centerOfMass);
            r.emplace<PhysicsMotion>(entity, PhysicsMotion{
                                                 .IsKinematic = m.isKinematic,
                                                 .Mass = m.mass ? std::optional{float(*m.mass)} : std::nullopt,
                                                 .CenterOfMass = com != vec3{0} ? std::optional{com} : std::nullopt,
                                                 .InertiaDiagonal = m.inertialDiagonal ? std::optional{ToVec3(*m.inertialDiagonal)} : std::nullopt,
                                                 .InertiaOrientation = m.inertialOrientation ? std::bit_cast<quat>(*m.inertialOrientation) : quat{1, 0, 0, 0},
                                                 .GravityFactor = float(m.gravityFactor),
                                             });
            if (const auto lv = ToVec3(m.linearVelocity), av = ToVec3(m.angularVelocity); lv != vec3{0} || av != vec3{0}) r.replace<PhysicsVelocity>(entity, PhysicsVelocity{lv, av});
        }
        if (rb->trigger) {
            std::visit(
                overloaded{
                    [&](const fastgltf::GeometryTrigger &t) {
                        if (r.all_of<ColliderShape>(entity)) return;
                        r.emplace<ColliderShape>(entity, ColliderShape{.Shape = ToPhysicsShape(asset, t.geometry), .MeshEntity = triangles_of(t.geometry.mesh)});
                        r.emplace<ColliderPolicy>(entity, ColliderPolicy{.AutoFitDims = false, .LockedKind = true});
                        r.emplace<TriggerTag>(entity);
                        r.patch<ColliderMaterial>(entity, [&](auto &m) { m.CollisionFilterEntity = resolve_filter(t.collisionFilter); });
                    },
                    [&](const fastgltf::NodeTrigger &t) {
                        std::vector<state::Entity> nodes;
                        nodes.reserve(t.nodes.size());
                        for (const auto n : t.nodes) {
                            if (n < asset.nodes.size()) nodes.emplace_back(objects.Of(n));
                        }
                        r.emplace<TriggerNodes>(entity, TriggerNodes{.Nodes = std::move(nodes), .CollisionFilterEntity = state::Null});
                    },
                },
                *rb->trigger
            );
        }
        if (rb->joint) {
            const auto def = ToIndex(rb->joint->joint, resources.JointDescriptions.size());
            r.emplace<PhysicsJoint>(entity, PhysicsJoint{.ConnectedNode = objects.Of(uint32_t(rb->joint->connectedNode)), .JointDescriptionEntity = def ? resources.JointDescriptions[*def] : state::Null, .EnableCollision = rb->joint->enableCollision});
        }
    }
}

void ImportAudio(state::Registry &r, const fastgltf::Asset &asset, const ImportedObjects &objects, const SourceAssets &sa) {
    if (asset.modalModels.empty() && asset.acousticSurfaces.empty()) return;

    std::vector<AcousticMaterial> acoustic_materials;
    acoustic_materials.reserve(asset.acousticMaterials.size());
    static constexpr auto MaterialDefaults = materials::acoustic::All.front().Properties;
    const auto validated = [](const auto &value, double fallback, auto &&ok, std::string_view field, std::string_view name) {
        const double v = value.value_or(fallback);
        if (std::isfinite(v) && ok(v)) return v;
        std::println(stderr, "Warning: KHR_audio_rigid_bodies acoustic material '{}' has an invalid {} ({}); using {}.", name, field, v, fallback);
        return fallback;
    };
    static constexpr auto positive = [](double v) { return v > 0; };
    static constexpr auto non_negative = [](double v) { return v >= 0; };
    for (const auto &m : asset.acousticMaterials) {
        const std::string name{m.name};
        acoustic_materials.emplace_back(AcousticMaterial{
            .Name = name,
            .Properties = {
                .Density = validated(m.density, MaterialDefaults.Density, positive, "density", name),
                .YoungModulus = validated(m.youngsModulus, MaterialDefaults.YoungModulus, positive, "youngsModulus", name),
                .PoissonRatio = validated(m.poissonRatio, MaterialDefaults.PoissonRatio, [](double v) { return v > -1 && v < 0.5; }, "poissonRatio", name),
                .Alpha = validated(m.alpha, MaterialDefaults.Alpha, non_negative, "alpha", name),
                .Beta = validated(m.beta, MaterialDefaults.Beta, non_negative, "beta", name),
            },
        });
    }

    const auto read_accessor = [&]<typename T>(size_t accessor_index) {
        const auto &acc = asset.accessors[accessor_index];
        std::vector<T> out(acc.count);
        fastgltf::copyFromAccessor<T>(asset, acc, out.data());
        return out;
    };
    const auto read_scalars = [&](size_t i) { return read_accessor.template operator()<float>(i); };
    const auto read_vec3s = [&](size_t i) { return read_accessor.template operator()<vec3>(i); };
    const auto read_indices = [&](size_t i) { return read_accessor.template operator()<uint32_t>(i); };

    const auto all_finite = [](const auto &values) {
        return std::ranges::all_of(values, [](const auto &v) {
            if constexpr (std::same_as<std::decay_t<decltype(v)>, vec3>) return std::isfinite(v.x) && std::isfinite(v.y) && std::isfinite(v.z);
            else return std::isfinite(v);
        });
    };
    const auto read_model = [&](const fastgltf::ModalModel &m) -> ModalModes {
        const auto accessors = asset.accessors.size();
        const auto freqs = ToIndex(m.frequencies, accessors), decays = ToIndex(m.decayRates, accessors);
        const auto positions = ToIndex(m.positions, accessors), shapes = ToIndex(m.shapes, accessors);
        if (!freqs || !decays || !positions || !shapes) return {};

        ModalModes modes{{.Freqs = read_scalars(*freqs), .Positions = read_vec3s(*positions)}};
        const auto decay_rates = read_scalars(*decays);
        const auto shapes_flat = read_vec3s(*shapes);
        const uint32_t n_modes = modes.Freqs.size(), n_points = modes.Positions.size();
        if (n_modes == 0 || n_points == 0 || decay_rates.size() != n_modes || shapes_flat.size() != size_t(n_modes) * n_points) return {};
        if (!all_finite(modes.Freqs) || !all_finite(decay_rates) || !all_finite(modes.Positions) || !all_finite(shapes_flat)) return {};
        if (std::ranges::any_of(modes.Freqs, [](float f) { return f <= 0; })) return {};
        if (std::ranges::any_of(decay_rates, [](float d) { return d < 0; })) return {};

        modes.T60s.resize(n_modes);
        for (uint32_t k = 0; k < n_modes; ++k) modes.T60s[k] = decay_rates[k] > 0 ? float(Ln1000 / decay_rates[k]) : 0.f;
        // Convert mode-major shapes at m*P + i to Shapes[i][m].
        modes.Shapes.assign(n_points, std::vector<vec3>(n_modes));
        for (uint32_t mode = 0; mode < n_modes; ++mode) {
            for (uint32_t i = 0; i < n_points; ++i) modes.Shapes[i][mode] = shapes_flat[mode * n_points + i];
        }
        if (const auto indices = ToIndex(m.indices, accessors)) {
            auto tris = read_indices(*indices);
            if (tris.size() % 3 == 0 && std::ranges::all_of(tris, [n_points](uint32_t i) { return i < n_points; })) modes.Indices = std::move(tris);
            else std::println(stderr, "Warning: KHR_audio_rigid_bodies modal model '{}' has sample surface indices outside its sample points; ignoring them.", std::string{m.name});
        }
        return modes;
    };
    // Empty entries preserve source indices.
    std::vector<ModalModes> models;
    models.reserve(asset.modalModels.size());
    for (const auto &m : asset.modalModels) {
        models.emplace_back(read_model(m));
        if (models.back().Freqs.empty()) {
            std::println(stderr, "Warning: KHR_audio_rigid_bodies modal model '{}' has accessors that do not match, or a frequency at or below zero, or a negative decay rate; ignoring it.", std::string{m.name});
        }
    }

    std::vector<ContactSurface> surfaces;
    surfaces.reserve(asset.acousticSurfaces.size());
    for (const auto &s : asset.acousticSurfaces) {
        static constexpr ContactSurface Defaults{};
        ContactSurface surface{
            .Name = std::string{s.name},
            .Roughness = float(s.roughness.value_or(Defaults.Roughness)),
            .CorrelationLength = float(s.correlationLength.value_or(Defaults.CorrelationLength)),
            .SpectralSlope = float(s.spectralSlope.value_or(Defaults.SpectralSlope)),
            .ShortWavelength = float(s.shortWavelength.value_or(Defaults.ShortWavelength)),
            .Waviness = float(s.waviness.value_or(Defaults.Waviness)),
            .WavinessLength = float(s.wavinessLength.value_or(Defaults.WavinessLength)),
            .SampleSpacing = float(s.sampleSpacing.value_or(0.0)),
        };
        if (const auto profile = ToIndex(s.profile, asset.accessors.size())) surface.Profile = read_scalars(*profile);
        if (const auto texture = s.normalTexture.has_value() ? ToIndex(s.normalTexture->textureIndex, sa.Textures.size()) : std::nullopt; texture && !sa.Textures[*texture].Images.empty()) {
            surface.NormalTexture = SurfaceNormalTexture{
                .ImageEntity = sa.Textures[*texture].Images.front(),
                .Uv = UvSetName(uint32_t(s.normalTexture->texCoordIndex)),
                .Scale = float(s.normalTexture->scale),
            };
        }
        surfaces.emplace_back(std::move(surface));
    }

    const auto modal_model = [&](const auto &rigid_body) -> std::optional<uint32_t> {
        const auto i = ToIndex(rigid_body.modalModel, models.size());
        return i && !models[*i].Freqs.empty() ? i : std::nullopt;
    };
    const auto drawn_mesh = [&](state::Entity entity) {
        const auto *geometry = r.try_get<const ObjectGeometry>(entity);
        return geometry && HasMesh(r, geometry->Entity) ? geometry->Entity : state::Null;
    };
    // Map each model's samples to the nearest vertices once per mesh.
    std::map<std::pair<uint32_t, state::Entity>, std::vector<uint32_t>> vertices_by_model_mesh;
    {
        std::vector<std::pair<uint32_t, state::Entity>> keys;
        std::vector<RecordPoints> queries;
        for (uint32_t node_index = 0; node_index < asset.nodes.size(); ++node_index) {
            const auto &source_node = asset.nodes[node_index];
            const auto entity = objects.Of(node_index);
            if (!source_node.audioRigidBody.has_value() || entity == state::Null) continue;
            const auto model_index = modal_model(*source_node.audioRigidBody);
            const auto mesh_entity = drawn_mesh(entity);
            if (!model_index || mesh_entity == state::Null || !vertices_by_model_mesh.try_emplace({*model_index, mesh_entity}).second) continue;
            keys.emplace_back(*model_index, mesh_entity);
            queries.push_back({GetMesh(r, mesh_entity).GetStoreId(), models[*model_index].Positions});
        }
        auto vertices = NearestVertexOrdinals(r.Resources.get<const MeshStore>(), GetMeshPipelines(r), queries);
        for (uint32_t q = 0u; q < keys.size(); ++q) vertices_by_model_mesh.at(keys[q]) = std::move(vertices[q]);
    }
    for (uint32_t node_index = 0; node_index < asset.nodes.size(); ++node_index) {
        const auto &source_node = asset.nodes[node_index];
        const auto entity = objects.Of(node_index);
        if (!source_node.audioRigidBody.has_value() || entity == state::Null) continue;
        const auto &rigid_body = *source_node.audioRigidBody;

        const auto surface_index = ToIndex(rigid_body.acousticSurface, asset.acousticSurfaces.size());
        if (surface_index) r.emplace_or_replace<ContactSurface>(entity, surfaces[*surface_index]);

        const auto model_index = modal_model(rigid_body);
        const auto material_index = [&]() -> std::optional<uint32_t> {
            if (model_index) {
                if (const auto i = ToIndex(asset.modalModels[*model_index].material, acoustic_materials.size())) return i;
            }
            if (surface_index) return ToIndex(asset.acousticSurfaces[*surface_index].material, acoustic_materials.size());
            return std::nullopt;
        }();
        if (material_index) r.emplace_or_replace<AcousticMaterial>(entity, acoustic_materials[*material_index]);

        if (!model_index) continue;
        auto model = models[*model_index];
        model.BakedScale = vec3{1.f};
        if (const auto mesh_entity = drawn_mesh(entity); mesh_entity != state::Null) model.Vertices = vertices_by_model_mesh.at({*model_index, mesh_entity});
        const bool excitable = !model.Vertices.empty();
        r.emplace<ModalModes>(entity, std::move(model));
        if (const auto &mp = asset.modalModels[*model_index].massProperties; mp.has_value()) {
            const auto &q = mp->inertiaOrientation;
            r.emplace<MassProperties>(entity, MassProperties{
                                                  .Mass = mp->mass,
                                                  .CenterOfMass = ToVec3(mp->centerOfMass),
                                                  .InertiaDiagonal = ToVec3(mp->inertiaDiagonal),
                                                  .InertiaOrientation = std::bit_cast<quat>(q),
                                              });
            // Scale solved mass by the cube of node scale.
            if (const auto *motion = r.try_get<const PhysicsMotion>(entity); motion && IsAuthoritativeDynamicBody(*motion)) {
                const auto *trs = std::get_if<fastgltf::TRS>(&source_node.transform);
                const float node_scale = trs ? MeanScale(std::bit_cast<vec3>(trs->scale)) : 1.f;
                const float sized_mass = float(mp->mass) * node_scale * node_scale * node_scale;
                const float body_mass = motion->Mass.value_or(DefaultMass);
                if (std::abs(body_mass - sized_mass) > 1e-3f * std::max(body_mass, sized_mass)) {
                    const auto name = source_node.name.empty() ? std::format("node {}", node_index) : std::string{source_node.name};
                    std::println(
                        stderr, "Warning: '{}': KHR_audio_rigid_bodies mass ({:.4g} kg at the node's scale) disagrees with its KHR_physics_rigid_bodies rigid body ({:.4g} kg); using the rigid body for contact dynamics.",
                        name, sized_mass, body_mass
                    );
                }
            }
        } else if (const auto *motion = r.try_get<const PhysicsMotion>(entity); motion && motion->Mass) {
            r.emplace<MassProperties>(entity, MassProperties{
                                                  .Mass = *motion->Mass,
                                                  .CenterOfMass = motion->CenterOfMass.value_or(vec3{0}),
                                                  .InertiaDiagonal = motion->InertiaDiagonal.value_or(vec3{0}),
                                                  .InertiaOrientation = motion->InertiaOrientation,
                                              });
        }
        if (excitable) r.emplace<SoundVerticesModel>(entity, SoundVerticesModel::Modal);
        if (rigid_body.gain != fastgltf::num(1)) r.emplace<ModalGain>(entity, ModalGain{rigid_body.gain});
    }
}

struct ImportedArmatures {
    std::vector<state::Entity> Objects;
    std::vector<NodeEntity> Bones;
};

ImportedArmatures ImportArmatures(state::Registry &r, const fastgltf::Asset &asset, const NodePlan &plan, std::span<const ArmaturePlan> groups, const ImportedObjects &objects, std::string_view name_prefix) {
    auto &meshes = r.Resources.get<MeshStore>();
    ImportedArmatures out;
    out.Objects.reserve(groups.size());
    std::vector<std::vector<uint32_t>> nodes_by_skin(asset.skins.size());
    for (uint32_t node_index = 0; node_index < asset.nodes.size(); ++node_index) {
        if (const auto skin_index = ToIndex(asset.nodes[node_index].skinIndex, asset.skins.size())) nodes_by_skin[*skin_index].emplace_back(node_index);
    }
    for (uint32_t group_index = 0; group_index < groups.size(); ++group_index) {
        const auto &group = groups[group_index];
        const auto arma_node = group.ArmaNode;
        const auto armature_data_entity = r.create();
        auto &armature = r.emplace<Armature>(armature_data_entity);

        std::unordered_map<uint32_t, BoneId> bone_id_by_node;
        bone_id_by_node.reserve(group.BoneNodes.size());
        for (uint32_t k = 0; k < group.BoneNodes.size(); ++k) {
            const auto node = group.BoneNodes[k];
            const auto parent_bone_id = group.BoneParents[k] ? std::optional{bone_id_by_node.at(*group.BoneParents[k])} : std::nullopt;
            const auto bone_id = armature.AddBone(MakeNodeName(asset, node), parent_bone_id, group.RestLocals[k], node);
            bone_id_by_node.emplace(node, bone_id);
            if (const auto object = objects.Of(node);
                object != state::Null && r.all_of<ObjectGeometry>(object) && !r.all_of<PhysicsMotion>(object) && !r.all_of<BoneAttachment>(object)) {
                r.emplace<BoneAttachment>(object, armature_data_entity, bone_id);
            }
        }

        // Preserve source joint order to align JOINTS_n indices with skin.joints and inverseBindMatrices.
        for (const auto skin_index : group.SkinIndices) {
            const auto &skin = asset.skins[skin_index];
            ArmatureImportedSkin imported_skin{
                .SkinIndex = skin_index,
                .SkeletonNodeIndex = ToIndex(skin.skeleton, asset.nodes.size()),
                .AnchorNodeIndex = arma_node,
                .Name = std::string(skin.name),
                .InverseBindMatrices = LoadInverseBindMatrices(asset, skin, skin.joints.size()),
            };
            imported_skin.OrderedJointNodeIndices.reserve(skin.joints.size());
            for (const auto joint_idx : skin.joints) imported_skin.OrderedJointNodeIndices.emplace_back(uint32_t(joint_idx));
            armature.Skins.emplace_back(std::move(imported_skin));
        }
        armature.FinalizeStructure();

        const auto armature_entity = r.create();
        out.Objects.emplace_back(armature_entity);
        EmplaceObject(r, armature_entity, ObjectType::Armature);
        r.emplace<ArmatureObject>(armature_entity, armature_data_entity);
        r.emplace<Transform>(armature_entity, arma_node ? ToTransform(plan.WorldTransforms[*arma_node]) : Transform{});
        const mat4 armature_world = ToMatrix(ComposeTransform(r, armature_entity, state::Null, {}));
        const auto skin_name = [&]() -> std::string {
            for (const auto skin_index : group.SkinIndices) {
                if (const auto &name = asset.skins[skin_index].name; !name.empty()) return std::string(name);
            }
            return {};
        }();
        EmplaceUniqueName(r, armature_entity, skin_name.empty() ? std::format("{}_Armature{}", name_prefix, group_index) : skin_name);
        GltfNode armature_node{.EmptyName = skin_name.empty()};
        r.emplace<GltfNode>(armature_entity, std::move(armature_node));

        if (arma_node) {
            // Place the armature at its anchor object's origin or preserve the anchor's world transform under other ancestors.
            if (const auto anchor = objects.Of(*arma_node); anchor != state::Null) {
                r.replace<Transform>(armature_entity, Transform{});
                SetParent(r, armature_entity, anchor);
            } else if (const auto ancestor = plan.NearestObjectAncestor[*arma_node]; ancestor && objects.Of(*ancestor) != state::Null) {
                SetParentKeepWorld(r, std::span{&armature_entity, 1u}, objects.Of(*ancestor), {});
            }
        }

        std::vector<state::Entity> skinned;
        for (uint32_t skin_slot = 0; skin_slot < group.SkinIndices.size(); ++skin_slot) {
            for (const auto node_index : nodes_by_skin[group.SkinIndices[skin_slot]]) {
                for (const auto &[_, mesh_object_entity] : objects.OfNode(node_index)) {
                    if (!r.all_of<ObjectGeometry>(mesh_object_entity)) continue;
                    r.emplace_or_replace<ArmatureModifier>(mesh_object_entity, armature_data_entity, armature_entity, skin_slot);
                    r.emplace_or_replace<Transform>(mesh_object_entity, Transform{});
                    skinned.emplace_back(mesh_object_entity);
                }
            }
        }
        ::CreateBoneEntities(r, meshes, armature_entity, armature_data_entity);
        for (const auto mesh_object_entity : skinned) SetParent(r, mesh_object_entity, armature_entity);
        const auto &bone_entities = r.get<const ArmatureObject>(armature_entity).BoneEntities;
        for (uint32_t i = 0; i < armature.Bones.size(); ++i) {
            const auto joint_node_index = armature.Bones[i].JointNodeIndex;
            if (!joint_node_index) continue;
            auto bone_node = SourceGltfNode(plan, *joint_node_index);
            bone_node.EmptyName = asset.nodes[*joint_node_index].name.empty();
            r.emplace<GltfNode>(bone_entities[i], std::move(bone_node));
            out.Bones.emplace_back(*joint_node_index, bone_entities[i]);
        }

        const auto find_physics_ancestor_entity = [&](uint32_t node_index) -> state::Entity {
            for (std::optional<uint32_t> cur = node_index; cur; cur = plan.Parents[*cur]) {
                if (const auto object = objects.Of(*cur); object != state::Null && r.all_of<PhysicsMotion>(object)) return object;
            }
            return state::Null;
        };
        for (uint32_t i = 0; i < armature.Bones.size(); ++i) {
            const auto &bone = armature.Bones[i];
            if (!bone.JointNodeIndex) continue;
            const auto target = find_physics_ancestor_entity(*bone.JointNodeIndex);
            if (target == state::Null) continue;
            r.emplace<BoneConstraints>(bone_entities[i], BoneConstraints{.Stack = {BoneConstraint{
                                                                             .TargetEntity = target,
                                                                             .Influence = 1.f,
                                                                             .Data = ChildOfData{.InverseMatrix = Inverse(ToMatrix(ComposeTransform(r, target, state::Null, {}))) * (armature_world * bone.RestWorld)},
                                                                         }}});
        }
    }
    return out;
}

void ApplySourceVisibility(state::Registry &r, const fastgltf::Asset &asset, const ImportedObjects &objects, std::span<const NodeEntity> bones) {
    std::vector<state::Entity> stack;
    const auto hide = [&](uint32_t node_index, state::Entity e) {
        if (asset.nodes[node_index].visible) return;
        r.emplace<Visibility>(e, 0u);
        if (r.all_of<Hidden>(e)) return;
        stack.emplace_back(e);
        while (!stack.empty()) {
            const auto node = stack.back();
            stack.pop_back();
            Hide(r, node);
            for (const auto child : Children{&r, node}) {
                if (!r.all_of<Hidden>(child)) stack.emplace_back(child);
            }
        }
    };
    for (const auto &[node_index, e] : objects.Entities) hide(node_index, e);
    for (const auto &[node_index, e] : objects.Stubs) hide(node_index, e);
    for (const auto &[node_index, e] : bones) hide(node_index, e);
}

bool ImportAnimations(state::Registry &r, const fastgltf::Asset &asset, const ImportedObjects &objects, std::span<const state::Entity> armature_objects, std::span<const state::Entity> material_by_source, std::span<const state::Entity> scene_entities) {
    struct BoneTarget {
        state::Entity Entity;
        Transform Rest;
    };
    std::unordered_map<uint32_t, std::vector<BoneTarget>> bones_by_joint_node;
    for (const auto armature_object : armature_objects) {
        const auto &arm_obj = r.get<const ArmatureObject>(armature_object);
        const auto &armature = r.get<const Armature>(arm_obj.Entity);
        for (uint32_t i = 0; i < armature.Bones.size() && i < arm_obj.BoneEntities.size(); ++i) {
            if (armature.Bones[i].JointNodeIndex) bones_by_joint_node[*armature.Bones[i].JointNodeIndex].emplace_back(arm_obj.BoneEntities[i], armature.Bones[i].RestLocal);
        }
    }

    const auto &meshes = r.Resources.get<const MeshStore>();
    auto &weight_buffer = r.Resources.get<GpuBuffers>().MorphWeightBuffer;
    std::unordered_map<uint32_t, state::Entity> morph_object_by_node;
    for (const auto &[node_index, object_entity] : objects.Entities) {
        const auto *geometry = r.try_get<const ObjectGeometry>(object_entity);
        if (!geometry || !HasMesh(r, geometry->Entity)) continue;
        const auto &record = meshes.Get(*DrawnStoreId(r, geometry->Entity));
        if (record.MorphTargetCount == 0) continue;
        const auto &node_weights = asset.nodes[node_index].weights;
        auto weights = record.DefaultMorphWeights;
        if (!node_weights.empty()) {
            weights.assign(record.MorphTargetCount, 0.f);
            std::copy_n(node_weights.begin(), std::min(node_weights.size(), size_t(record.MorphTargetCount)), weights.begin());
        }
        r.emplace<MorphWeightRange>(object_entity, weight_buffer.Allocate(std::span<const float>{weights}));
        morph_object_by_node[node_index] = object_entity;
    }
    std::unordered_map<uint32_t, std::vector<state::Entity>> objects_by_camera, objects_by_light;
    for (const auto &[node_index, e] : objects.Entities) {
        const auto &node = asset.nodes[node_index];
        if (const auto camera = ToIndex(node.cameraIndex, asset.cameras.size())) objects_by_camera[*camera].emplace_back(e);
        if (const auto light = ToIndex(node.lightIndex, asset.lights.size())) objects_by_light[*light].emplace_back(e);
    }

    struct ResolvedTarget {
        state::Entity Entity;
        ChannelTarget Target;
        std::optional<Transform> BoneRest;
        std::vector<float> Rest;
    };
    const auto resolve = [&](const fastgltf::AnimationChannel &channel) {
        std::vector<ResolvedTarget> targets;
        const gltf::PointerRow *row = nullptr;
        uint32_t index = 0;
        std::optional<uint32_t> element;
        if (channel.path == fastgltf::AnimationPath::Pointer) {
            const auto parsed = gltf::ParsePointer(channel.pointer);
            if (!parsed) return targets;
            row = parsed->Row;
            index = parsed->Index;
            element = parsed->Element;
        } else {
            if (!channel.nodeIndex) return targets;
            row = &gltf::NodePathRow(channel.path);
            index = uint32_t(*channel.nodeIndex);
        }
        switch (row->Space) {
            case gltf::PointerSpace::Node: {
                if (index >= asset.nodes.size()) break;
                if (row->Target.Component == state::Key<MorphWeightRange>()) {
                    const auto it = morph_object_by_node.find(index);
                    if (it == morph_object_by_node.end()) break;
                    auto target = animation::WeightsTarget(r, it->second);
                    if (element) {
                        if (*element >= target.Count) break;
                        target = WeightTarget(*element);
                    }
                    targets.emplace_back(it->second, target);
                    break;
                }
                if (const auto it = bones_by_joint_node.find(index); row->Target.Component == state::Key<PosedLocal>() && it != bones_by_joint_node.end()) {
                    for (const auto &bone : it->second) {
                        auto target = row->Target;
                        target.Component = state::Key<BoneDelta>();
                        targets.emplace_back(bone.Entity, target, bone.Rest);
                    }
                    break;
                }
                if (const auto object = objects.Of(index); object != state::Null) targets.emplace_back(object, row->Target);
                break;
            }
            case gltf::PointerSpace::Material: {
                if (index >= material_by_source.size()) break;
                targets.emplace_back(material_by_source[index], row->Target);
                // Packed channels share their texture's transform.
                const auto mirror = [&](size_t from, size_t to) {
                    if (row->Target.Offset < from || row->Target.Offset >= from + sizeof(::TextureInfo)) return;
                    auto target = row->Target;
                    target.Offset = uint16_t(target.Offset - from + to);
                    targets.emplace_back(material_by_source[index], target);
                };
                mirror(offsetof(PBRMaterial, RoughnessTexture), offsetof(PBRMaterial, MetallicTexture));
                mirror(offsetof(PBRMaterial, BaseColorTexture), offsetof(PBRMaterial, OpacityTexture));
                // A normal texture's one scale scales both axes of the tangent plane.
                for (const auto scale : {offsetof(PBRMaterial, NormalScale), offsetof(PBRMaterial, Clearcoat) + offsetof(::Clearcoat, NormalScale)}) {
                    if (row->Target.Offset == scale) mirror(scale, scale + sizeof(float));
                }
                break;
            }
            case gltf::PointerSpace::ImageLight:
                for (uint32_t si = 0; si < asset.scenes.size(); ++si) {
                    if (ToIndex(asset.scenes[si].imageBasedLightIndex, asset.imageBasedLights.size()) == index) targets.emplace_back(scene_entities[si], row->Target);
                }
                break;
            case gltf::PointerSpace::Camera:
            case gltf::PointerSpace::Light: {
                const auto &objects_by_index = row->Space == gltf::PointerSpace::Camera ? objects_by_camera : objects_by_light;
                if (const auto it = objects_by_index.find(index); it != objects_by_index.end()) {
                    for (const auto e : it->second) targets.emplace_back(e, row->Target);
                }
                break;
            }
        }
        std::erase_if(targets, [&](ResolvedTarget &target) {
            target.Rest.resize(target.Target.Count);
            return !animation::ReadField(r, target.Entity, target.Target, target.Rest);
        });
        return targets;
    };

    auto &animations = r.get_or_emplace<Animations>(state::Document);
    const bool had_animations = !animations.Names.empty();
    bool any = false;
    for (const auto &anim : asset.animations) {
        std::vector<std::pair<state::Entity, AnimationChannel>> resolved;
        for (const auto &channel : anim.channels) {
            if (channel.samplerIndex >= anim.samplers.size()) continue;
            const auto targets = resolve(channel);
            if (targets.empty()) continue;
            const auto &sampler = anim.samplers[channel.samplerIndex];
            if (sampler.inputAccessor >= asset.accessors.size() || sampler.outputAccessor >= asset.accessors.size()) continue;
            const auto &input_accessor = asset.accessors[sampler.inputAccessor];
            const auto &output_accessor = asset.accessors[sampler.outputAccessor];
            if (input_accessor.count == 0) continue;
            const auto interp = targets.front().Target.Kind == ValueKind::Bool ? AnimationInterpolation::Step : ToInterp(sampler.interpolation);
            const uint32_t n = targets.front().Target.Count;
            const auto keys_expected = interp == AnimationInterpolation::CubicSpline ? input_accessor.count * 3 : input_accessor.count;
            // Weights use one scalar per target and other channels one element per key.
            const bool packed = targets.front().Target.Component == state::Key<MorphWeightRange>();
            if (n == 0 || (packed ? output_accessor.count != keys_expected * n : fastgltf::getNumComponents(output_accessor.type) != n || output_accessor.count != keys_expected)) continue;
            std::vector<float> times(input_accessor.count);
            fastgltf::copyFromAccessor<float>(asset, input_accessor, times.data());
            std::vector<float> values(keys_expected * n);
            if (packed || n == 1) fastgltf::copyFromAccessor<float>(asset, output_accessor, values.data());
            else if (n == 2) fastgltf::copyFromAccessor<vec2>(asset, output_accessor, reinterpret_cast<vec2 *>(values.data()));
            else if (n == 3) fastgltf::copyFromAccessor<vec3>(asset, output_accessor, reinterpret_cast<vec3 *>(values.data()));
            else fastgltf::copyFromAccessor<vec4>(asset, output_accessor, reinterpret_cast<vec4 *>(values.data()));
            if (interp != AnimationInterpolation::CubicSpline && targets.front().Target.Kind == ValueKind::Quaternion && n == 4) {
                for (size_t i = 0; i < values.size(); i += 4) {
                    const auto key = std::span{values}.subspan(i, 4);
                    const float length = std::sqrt(key[0] * key[0] + key[1] * key[1] + key[2] * key[2] + key[3] * key[3]);
                    if (length > 0) std::ranges::for_each(key, [length](float &v) { v /= length; });
                }
            }
            for (const auto &target : targets) {
                if (target.Target.Count != n) continue;
                AnimationChannel out{.Target = target.Target, .Interp = interp, .Times = {times.begin(), times.end()}, .Keys = values, .Rest = target.Target.Component == state::Key<PosedLocal>() ? std::vector<float>{} : target.Rest};
                if (target.BoneRest) ConvertBoneChannel(out, *target.BoneRest, true);
                resolved.emplace_back(target.Entity, std::move(out));
            }
        }
        if (resolved.empty()) continue;
        const auto index = uint32_t(animations.Names.size());
        animations.Names.emplace_back(anim.name);
        animation::InstallImportedChannels(r, index, resolved);
        any = true;
    }
    if (!had_animations) {
        animations.Active = 0;
        if (any) animation::EndTimelineAt(r, animation::LastKeySeconds(r, 0u));
    }
    return any;
}

void AssignSceneMemberships(state::Registry &r, const NodePlan &plan, std::span<const state::Entity> scene_entities, state::Entity acting, const ImportedObjects &objects, std::span<const state::Entity> armature_objects, std::span<const ArmaturePlan> groups) {
    const auto scenes_reaching = [&](std::span<const uint32_t> nodes) {
        std::vector<state::Entity> scenes;
        for (uint32_t si = 0; si < scene_entities.size(); ++si) {
            if (std::ranges::any_of(nodes, [&](uint32_t node) { return plan.SceneReach[si][node]; })) scenes.emplace_back(scene_entities[si]);
        }
        if (scenes.empty()) scenes.emplace_back(acting);
        return scenes;
    };
    const auto assign = [&](state::Entity e, std::vector<state::Entity> scenes) {
        if (!r.all_of<SceneParent>(e)) r.emplace_or_replace<SceneMembership>(e, std::move(scenes));
    };
    for (const auto &[node_index, e] : objects.Entities) assign(e, scenes_reaching(std::span{&node_index, 1u}));
    for (uint32_t i = 0; i < armature_objects.size(); ++i) {
        const auto &arma_node = groups[i].ArmaNode;
        assign(armature_objects[i], scenes_reaching(arma_node ? std::span{&*arma_node, 1u} : std::span<const uint32_t>{groups[i].BoneNodes}));
    }
}
} // namespace

std::expected<fastgltf::Asset, LoadError> ParseGltfAsset(const std::filesystem::path &path) { return ParseAsset(path); }

std::expected<LoadResult, LoadError> LoadGltf(const std::filesystem::path &source_path, state::Registry &r) {
    const profile::CpuScope scope{"LoadGltf"};

    // Complete validation before modifying the registry.
    ExtrasMap extras;
    const auto stored_path = project::ResolveAsset(r, source_path);
    auto parsed_asset = ParseAsset(stored_path, &extras);
    if (!parsed_asset) return std::unexpected{parsed_asset.error()};
    const auto &asset = *parsed_asset;
    if (asset.scenes.empty()) return std::unexpected{LoadError{.Message = std::format("glTF '{}' has no scenes.", source_path.string())}};
    const auto scene_index = uint32_t(asset.defaultScene.value_or(0));
    if (scene_index >= asset.scenes.size()) return std::unexpected{LoadError{.Message = std::format("glTF '{}' has invalid default scene index.", source_path.string())}};

    auto source_images = ReadImages(r, asset, stored_path);
    if (!source_images) return std::unexpected{LoadError{.Message = std::move(source_images.error())}};
    auto source_materials = ReadMaterials(asset);

    std::vector<std::expected<SourceMesh, std::string>> read_meshes(asset.meshes.size());
    ParallelFor(uint32_t(read_meshes.size()), [&](uint32_t mesh_index) { read_meshes[mesh_index] = ReadSourceMesh(asset, mesh_index); });
    std::vector<SourceMesh> source_meshes;
    source_meshes.reserve(read_meshes.size());
    for (auto &source_mesh : read_meshes) {
        if (!source_mesh) return std::unexpected{LoadError{.Message = std::move(source_mesh.error())}};
        source_meshes.emplace_back(std::move(*source_mesh));
    }

    const auto plan = PlanNodes(asset, scene_index);
    const bool any_object = std::ranges::any_of(plan.IsObjectEmitted, [](bool emitted) { return emitted; });
    const bool any_usable_skin = std::ranges::any_of(plan.SkinJointNodes, [](const auto &joints) { return !joints.empty(); });
    if (!any_object && !any_usable_skin) return std::unexpected{LoadError{.Message = std::format("glTF '{}' has no importable source objects or skins.", source_path.string())}};
    auto armature_plans = PlanArmatures(asset, plan, source_meshes, source_path);
    if (!armature_plans) return std::unexpected{LoadError{.Message = std::move(armature_plans.error())}};

    const auto frame_scene = FrameScene(r);
    if (r.view<const Scene>().size() + asset.scenes.size() - (frame_scene != state::Null ? 1u : 0u) > MaxScenes) {
        return std::unexpected{LoadError{.Message = std::format("glTF '{}' would bring the document past {} scenes.", source_path.string(), MaxScenes)}};
    }
    const auto acting = frame_scene != state::Null ? frame_scene : r.create();
    if (std::ranges::none_of(r.view<const SceneMembership>(), [&](state::Entity root) { return InScene(r, root, acting); })) {
        r.emplace_or_replace<Scene>(acting);
        r.remove<Name>(acting);
        r.emplace<Name>(acting, std::string{asset.scenes[scene_index].name});
        r.emplace_or_replace<SourceIndex>(acting, scene_index);
    }
    const auto physics = ImportPhysicsResources(r, asset);
    if (!asset.materialVariants.empty()) {
        ::MaterialVariants mv;
        mv.Names.reserve(asset.materialVariants.size());
        for (const auto &v : asset.materialVariants) mv.Names.emplace_back(v);
        r.emplace_or_replace<::MaterialVariants>(state::Document, std::move(mv));
    } else {
        r.remove<::MaterialVariants>(state::Document);
    }
    std::vector<state::Entity> images;
    images.reserve(source_images->size());
    for (uint32_t i = 0; i < source_images->size(); ++i) {
        auto &image = (*source_images)[i];
        images.push_back(AddImage(r, std::move(image.Source), image.MimeType, std::move(image.Name)));
        if (const auto image_extras = extras.extract(ExtrasKey(uint32_t(fastgltf::Category::Images), i))) image.Meta.Extras = std::move(image_extras.mapped());
        if (image.Meta.DataUri || image.Meta.DeclaredMimeType || image.Meta.Unnamed || !image.Meta.Extras.empty()) r.emplace<ImageSourceMeta>(images.back(), std::move(image.Meta));
    }
    auto source_assets = ReadSourceAssets(asset, std::move(extras));
    ReadTextures(asset, images, source_assets);
    auto materials = ImportMaterials(r, asset, source_assets, source_materials.Materials, source_materials.Metas);
    const auto mesh_entities = ImportMeshes(r, source_meshes, materials);
    const auto objects = ImportObjects(r, asset, plan, mesh_entities, scene_index);
    ImportNodePhysics(r, asset, objects, mesh_entities, physics);
    ImportAudio(r, asset, objects, source_assets);
    const auto armatures = ImportArmatures(r, asset, plan, *armature_plans, objects, source_path.stem().string());
    std::vector<state::Entity> scene_entities(asset.scenes.size(), acting);
    for (uint32_t i = 0; i < asset.scenes.size(); ++i) {
        if (i == scene_index) continue;
        scene_entities[i] = r.create();
        r.emplace<Scene>(scene_entities[i]);
        r.emplace<Name>(scene_entities[i], std::string{asset.scenes[i].name});
        r.emplace<SourceIndex>(scene_entities[i], i);
    }
    AssignSceneMemberships(r, plan, scene_entities, acting, objects, armatures.Objects, *armature_plans);
    ApplySourceVisibility(r, asset, objects, armatures.Bones);
    for (uint32_t i = 0; i < asset.scenes.size(); ++i) {
        if (const auto light = ToIndex(asset.scenes[i].imageBasedLightIndex, asset.imageBasedLights.size())) {
            const auto &src_ibl = asset.imageBasedLights[*light];
            r.emplace_or_replace<ImageLight>(scene_entities[i], ImageLight{Normalize(std::bit_cast<quat>(src_ibl.rotation)), std::max(0.f, src_ibl.intensity), ConvertIBL(src_ibl, *light, images)});
        } else {
            r.remove<ImageLight>(scene_entities[i]);
        }
    }
    const bool imported_animation = ImportAnimations(r, asset, objects, armatures.Objects, materials.EntityByGltfMaterial, scene_entities);

    r.get_or_emplace<PendingViewSetup>(state::Document).WorldOpacity = r.all_of<ImageLight>(acting) ? 1.f : 0.f;

    {
        // Objects by node, then armatures.
        std::vector<NodeEntity> ordered;
        ordered.reserve(objects.Entities.size() + armatures.Objects.size());
        for (const auto &[node_index, e] : objects.Entities) {
            if (InScene(r, e, acting)) ordered.emplace_back(node_index, e);
        }
        for (const auto e : armatures.Objects) {
            if (InScene(r, e, acting)) ordered.emplace_back(std::numeric_limits<uint32_t>::max(), e);
        }
        std::ranges::sort(ordered);
        SelectLoadedObjects(r, ordered | std::views::values | std::ranges::to<std::vector>());
    }
    r.emplace_or_replace<SourceAssets>(state::Document, std::move(source_assets));

    return LoadResult{.FirstCameraObject = objects.FirstCamera, .ImportedAnimation = imported_animation};
}

static_assert(ExtrasCameras == uint32_t(fastgltf::Category::Cameras) && ExtrasMeshes == uint32_t(fastgltf::Category::Meshes) && ExtrasNodes == uint32_t(fastgltf::Category::Nodes) && ExtrasLights == uint32_t(fastgltf::Category::Lights));

std::vector<state::Entity> OrderedScenes(const state::Registry &r) {
    const auto key = [&](state::Entity e) {
        const auto *index = r.try_get<const SourceIndex>(e);
        return std::pair{index ? index->Value : std::numeric_limits<uint32_t>::max(), state::Index(e)};
    };
    return SortedEntities(r.view<const Scene>(), [&](state::Entity a, state::Entity b) { return key(a) < key(b); });
}

std::optional<std::string_view> GetExtras(const SourceAssets &sa, uint32_t category, uint32_t source_index) {
    if (const auto it = sa.ExtrasByEntity.find(ExtrasKey(category, source_index)); it != sa.ExtrasByEntity.end()) return std::string_view{it->second};
    return std::nullopt;
}

namespace {
// Validate because the model-file readers index accessors unchecked.
std::optional<fastgltf::Asset> ValidAsset(const std::filesystem::path &file) {
    auto asset = ParseAsset(file);
    if (!asset || fastgltf::validate(*asset) != fastgltf::Error::None) return {};
    return std::move(*asset);
}
// Joints of the asset's first skin: Nodes by joint, and by node its joint and its closest joint above, or -1 for no joint
struct Skeleton {
    std::span<const size_t> Nodes;
    std::vector<int32_t> JointOf, JointAbove;
};
std::optional<Skeleton> SkeletonOf(const fastgltf::Asset &asset) {
    const std::vector<int32_t> none(asset.nodes.size(), -1);
    if (asset.skins.empty() || std::ranges::any_of(asset.skins[0].joints, [&](size_t node) { return node >= none.size(); })) return {};
    Skeleton skeleton{asset.skins[0].joints, none, none};
    for (size_t j = 0u; j < skeleton.Nodes.size(); ++j) skeleton.JointOf[skeleton.Nodes[j]] = int32_t(j);
    const auto parents = BuildNodeParentTable(asset);
    for (size_t n = 0u; n < none.size(); ++n) {
        size_t steps = 0u;
        for (auto parent = parents[n]; parent; parent = parents[*parent]) {
            // In a tree, every node reaches its root in fewer steps than there are nodes.
            if (++steps >= none.size()) return {};
            if (skeleton.JointAbove[n] < 0) skeleton.JointAbove[n] = skeleton.JointOf[*parent];
        }
    }
    return skeleton;
}
// The accessor's components, or empty if its elements are not of type T
template<typename T> auto Components(const fastgltf::Asset &asset, size_t accessor) {
    const auto &read = asset.accessors[accessor];
    std::vector<typename fastgltf::ElementTraits<T>::component_type> components;
    if (read.type == fastgltf::ElementTraits<T>::type) {
        components.resize(read.count * fastgltf::getNumComponents(read.type));
        fastgltf::copyFromAccessor<T>(asset, read, reinterpret_cast<T *>(components.data()));
    }
    return components;
}
} // namespace

std::optional<ml::MaterialImages> ReadMaterialImages(const std::filesystem::path &file) {
    const auto asset = ValidAsset(file);
    if (!asset || asset->materials.empty()) return {};
    const auto encoded = [&](const auto &slot) -> std::vector<std::byte> {
        if (!slot || !asset->textures[slot->textureIndex].imageIndex) return {};
        const auto *view = std::get_if<fastgltf::sources::BufferView>(&asset->images[*asset->textures[slot->textureIndex].imageIndex].data);
        if (!view) return {};
        const auto bytes = fastgltf::DefaultBufferDataAdapter{}(*asset, view->bufferViewIndex);
        return {bytes.begin(), bytes.end()};
    };
    const auto &surface = asset->materials[0].pbrData;
    ml::MaterialImages found{encoded(surface.baseColorTexture), encoded(surface.metallicRoughnessTexture)};
    if (found.BaseColor.empty() || found.MetallicRoughness.empty()) return {};
    return found;
}

std::optional<ml::Rig> ReadRig(const std::filesystem::path &file) {
    const auto asset = ValidAsset(file);
    const auto skeleton = asset ? SkeletonOf(*asset) : std::nullopt;
    if (!skeleton || asset->meshes.empty() || asset->meshes[0].primitives.empty()) return {};
    const auto inverse = LoadInverseBindMatrices(*asset, asset->skins[0], uint32_t(skeleton->Nodes.size()));
    const auto &primitive = asset->meshes[0].primitives[0];
    const auto position = primitive.findAttribute("POSITION"), joint = primitive.findAttribute("JOINTS_0"), weight = primitive.findAttribute("WEIGHTS_0");
    if (inverse.empty() || position == primitive.attributes.end() || joint == primitive.attributes.end() || weight == primitive.attributes.end()) return {};
    ml::Rig rig{
        .Points = Components<vec3>(*asset, position->accessorIndex),
        .Bones = Components<fastgltf::math::u16vec4>(*asset, joint->accessorIndex),
        .Weights = Components<vec4>(*asset, weight->accessorIndex),
    };
    for (size_t j = 0u; j < inverse.size(); ++j) {
        const auto node = skeleton->Nodes[j];
        rig.Names.push_back(std::string{asset->nodes[node].name}), rig.Parents.push_back(skeleton->JointAbove[node]);
        const auto rest = Inverse(inverse[j])[3];
        rig.Joints.insert(rig.Joints.end(), {rest.x, rest.y, rest.z});
    }
    const auto count = rig.Points.size() / 3u;
    if (count == 0u || rig.Bones.size() != count * 4u || rig.Weights.size() != count * 4u) return {};
    for (size_t v = 0u; v < count; ++v) {
        auto *bones = &rig.Bones[v * 4u];
        auto &weights = reinterpret_cast<vec4 &>(rig.Weights[v * 4u]);
        for (size_t c = 0u; c < 4u; ++c) {
            if (bones[c] >= inverse.size() || !std::isfinite(weights[c]) || weights[c] <= 0.f) bones[c] = 0u, weights[c] = 0.f;
        }
        // Bind unweighted vertices to the first joint.
        if (weights == vec4{0.f}) weights[0] = 1.f;
        NormalizeWeights(std::span{&weights, 1u});
    }
    return rig;
}

std::optional<ml::Motion> ReadMotion(const std::filesystem::path &file) {
    const auto asset = ValidAsset(file);
    const auto skeleton = asset ? SkeletonOf(*asset) : std::nullopt;
    if (!skeleton || asset->animations.empty()) return {};
    const auto &animation = asset->animations[0];
    const size_t joints = skeleton->Nodes.size();
    ml::Motion motion;
    for (const auto &channel : animation.channels) {
        const bool rotates = channel.path == fastgltf::AnimationPath::Rotation;
        if (!channel.nodeIndex || *channel.nodeIndex >= asset->nodes.size() || skeleton->JointOf[*channel.nodeIndex] < 0 || (!rotates && channel.path != fastgltf::AnimationPath::Translation)) continue;
        const auto &sampler = animation.samplers[channel.samplerIndex];
        const auto times = Components<float>(*asset, sampler.inputAccessor);
        const auto values = rotates ? Components<vec4>(*asset, sampler.outputAccessor) : Components<vec3>(*asset, sampler.outputAccessor);
        if (times.empty() || values.size() != times.size() * (rotates ? 4u : 3u)) continue;
        // Use the first channel's times and skip channels keyed at other times.
        if (motion.Times.empty()) {
            motion.Times = times;
            motion.Rotations.assign(times.size() * joints * 4u, 0.f);
            for (size_t q = 3u; q < motion.Rotations.size(); q += 4u) motion.Rotations[q] = 1.f;
        }
        if (times != motion.Times) continue;
        const auto joint = uint32_t(skeleton->JointOf[*channel.nodeIndex]);
        if (rotates) {
            std::ranges::copy(values, &motion.Rotations[joint * values.size()]);
        } else if (skeleton->JointAbove[*channel.nodeIndex] < 0 && motion.Root.empty()) {
            motion.RootJoint = joint, motion.Root = values;
        }
    }
    if (motion.Times.empty()) return {};
    return motion;
}
} // namespace gltf
