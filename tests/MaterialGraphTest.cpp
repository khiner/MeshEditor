#include "GraphFixture.h"
#include "Paths.h"
#include "gltf/SourceAssets.h"
#include "graph/MaterialGraphs.h"
#include "graph/OpNodes.h"
#include "metal/MetalCpp.h"
#include "viewport/FrameState.h"
#include "viewport/MaterialPreview.h"

using boost::ut::expect;

namespace {
using namespace graph;
using action::nodes::AddMaterialGraph, action::nodes::Link;

const auto Textures = std::filesystem::path{MESHEDITOR_SOURCE_DIR} / "external/glTF-Sample-Assets/Models/NormalTangentTest/glTF";

struct Scratch {
    TestDir Dir;
    Scratch(GraphFixture &f, std::string_view name) : Dir{std::format("/tmp/mesheditor-scratch/material-{}", name).c_str()} { f.Begin(Dir.Path); }
};

// Disable overlays and anisotropic filtering to match graph and material texture filtering.
void MaterialView(Fixture &f) {
    f.Do(action::view::SetViewportShading{FirstViewport(f.R), ViewportShadingMode::MaterialPreview});
    f.Do(action::UpdateOf<&ViewportDisplay::ShowOverlays>(FirstViewport(f.R), false));
    f.Do(action::UpdateOf<&AnisotropicFilter::Value>(state::Document, AnisotropicFilterLevel::Off));
}
state::Entity ActiveMaterial(Fixture &f) {
    MaterialView(f);
    f.Do(action::object::AddMaterial{0u});
    return NewestMaterial(f);
}
state::Entity MaterialCube(Fixture &f, PrimitiveParameters shape = primitive::Cube{}, vec3 position = {}) {
    f.Add(action::object::AddMeshPrimitive{std::move(shape), std::make_unique<MeshObjectCreateInfo>(MeshObjectCreateInfo{.Transform = {.P = position}})});
    return ActiveMaterial(f);
}
template<typename T> void SetField(Fixture &f, state::Entity material, uint16_t offset, T value) { f.Do(action::object::UpdateMaterial<T>{material, offset, value}); }
void SetValue(Fixture &f, state::Entity material, uint16_t offset, const std::vector<float> &value) {
    if (value.size() == 1u) SetField(f, material, offset, value[0]);
    else SetField(f, material, offset, vec3{value[0], value[1], value[2]});
}
void SetConstant(GraphFixture &f, state::Entity node, std::string_view input, const std::vector<float> &value) {
    f.Do(OpInputOf(node, input, action::nodes::OpLiteral{value.size() == 1u ? mx::Type::Float : mx::Type::Color3, value | std::views::transform([](float v) { return std::bit_cast<uint32_t>(v); }) | std::ranges::to<std::vector>()}));
}
state::Entity Constant(GraphFixture &f, state::Entity material, const std::vector<float> &value) {
    const auto constant = f.Append(material, "constant");
    SetConstant(f, constant, "value", value);
    return constant;
}
state::Entity AddImage(Fixture &f, const std::filesystem::path &path) {
    f.Do(action::object::AddImage{path});
    return FindActiveNode(f.R);
}
uint32_t ImageSlot(Fixture &f, const std::filesystem::path &path) { return f.R.get<const ::Image>(AddImage(f, path)).Slot; }
// Sample the image at the first UV set.
state::Entity Image(GraphFixture &f, state::Entity material, ImageRead read, mx::Type type) {
    const auto node = f.Append(material, "image");
    f.Do(OpInputOf(node, "default", action::nodes::OpLiteral{type, std::vector<uint32_t>(mx::Words(type))}));
    f.Do(OpInputOf(node, "file", read));
    return node;
}
// Remap sampled normals to [-1, 1].
state::Entity DecodedNormal(GraphFixture &f, state::Entity material, ImageRead read) {
    const auto multiply = f.Append(material, "multiply", {From("in1", Image(f, material, read, mx::Type::Vector3)), Literal("in2", 2.f)});
    return f.Append(material, "subtract", {From("in1", multiply), Literal("in2", 1.f)});
}

constexpr auto Offset(auto member) { return uint16_t(reinterpret_cast<std::size_t>(&(static_cast<const PBRMaterial *>(nullptr)->*member))); }
template<typename E> constexpr uint16_t Nested(auto member, auto inner) { return uint16_t(Offset(member) + reinterpret_cast<std::size_t>(&(static_cast<const E *>(nullptr)->*inner))); }
// Use blending for per-fragment shading.
void Blend(Fixture &f, state::Entity material) {
    SetField(f, material, Offset(&PBRMaterial::AlphaMode), MaterialAlphaMode::Blend);
    SetField(f, material, uint16_t(Offset(&PBRMaterial::BaseColorFactor) + 3u * sizeof(float)), .5f);
}

// Pair a graph constant with its equivalent material field and an alternate test value.
struct ConstantCase {
    const char *Name;
    PbrInput Input;
    uint16_t Field;
    std::vector<float> Value, Other;
    std::function<void(Fixture &, state::Entity)> Setup{};
};

std::vector<ConstantCase> ConstantCases() {
    return {
        {"base_color", PbrInput::BaseColor, Offset(&PBRMaterial::BaseColorFactor), {.2f, .5f, .8f}, {.9f, .1f, .1f}},
        {"displacement", PbrInput::Displacement, Offset(&PBRMaterial::Displacement), {.2f}, {-.1f}},
        {"metallic", PbrInput::Metallic, Offset(&PBRMaterial::MetallicFactor), {.7f}, {.1f}},
        {"roughness", PbrInput::Roughness, Offset(&PBRMaterial::RoughnessFactor), {.35f}, {.9f}},
        {"specular", PbrInput::Specular, Nested<Specular>(&PBRMaterial::Specular, &Specular::Factor), {.4f}, {1.f}},
        {"specular_color", PbrInput::SpecularColor, Nested<Specular>(&PBRMaterial::Specular, &Specular::ColorFactor), {.9f, .6f, .3f}, {1.f, 1.f, 1.f}},
        {"ior", PbrInput::Ior, Offset(&PBRMaterial::Ior), {2.5f}, {1.2f}},
        {"emissive", PbrInput::Emissive, Offset(&PBRMaterial::EmissiveFactor), {.3f, .1f, .05f}, {0.f, 0.f, 0.f}},
        {"blended base_color", PbrInput::BaseColor, Offset(&PBRMaterial::BaseColorFactor), {.2f, .5f, .8f}, {.9f, .1f, .1f}, Blend},
        {"blended roughness", PbrInput::Roughness, Offset(&PBRMaterial::RoughnessFactor), {.35f}, {.9f}, Blend},
        {"clearcoat", PbrInput::Clearcoat, Nested<Clearcoat>(&PBRMaterial::Clearcoat, &Clearcoat::Factor), {.6f}, {.1f}},
        {"clearcoat_roughness", PbrInput::ClearcoatRoughness, Nested<Clearcoat>(&PBRMaterial::Clearcoat, &Clearcoat::RoughnessFactor), {.3f}, {.8f}, [](Fixture &f, state::Entity m) {
             SetField(f, m, Nested<Clearcoat>(&PBRMaterial::Clearcoat, &Clearcoat::Factor), 1.f);
         }},
        {"sheen_color", PbrInput::SheenColor, Nested<Sheen>(&PBRMaterial::Sheen, &Sheen::ColorFactor), {.5f, .2f, .7f}, {.1f, .1f, .1f}, [](Fixture &f, state::Entity m) {
             SetField(f, m, Nested<Sheen>(&PBRMaterial::Sheen, &Sheen::RoughnessFactor), .5f);
         }},
        {"sheen_roughness", PbrInput::SheenRoughness, Nested<Sheen>(&PBRMaterial::Sheen, &Sheen::RoughnessFactor), {.4f}, {.9f}, [](Fixture &f, state::Entity m) {
             SetField(f, m, Nested<Sheen>(&PBRMaterial::Sheen, &Sheen::ColorFactor), vec3{.5f, .4f, .3f});
         }},
        {"iridescence", PbrInput::Iridescence, Nested<Iridescence>(&PBRMaterial::Iridescence, &Iridescence::Factor), {.8f}, {.2f}},
        {"iridescence_thickness", PbrInput::IridescenceThickness, Nested<Iridescence>(&PBRMaterial::Iridescence, &Iridescence::ThicknessMaximum), {250.f}, {600.f}, [](Fixture &f, state::Entity m) {
             SetField(f, m, Nested<Iridescence>(&PBRMaterial::Iridescence, &Iridescence::Factor), 1.f);
         }},
        {"anisotropy_strength", PbrInput::AnisotropyStrength, Nested<Anisotropy>(&PBRMaterial::Anisotropy, &Anisotropy::Strength), {.6f}, {.1f}, [](Fixture &f, state::Entity m) {
             SetField(f, m, Offset(&PBRMaterial::RoughnessFactor), .4f);
         }},
        {"anisotropy_rotation", PbrInput::AnisotropyRotation, Nested<Anisotropy>(&PBRMaterial::Anisotropy, &Anisotropy::Rotation), {.8f}, {2.f}, [](Fixture &f, state::Entity m) {
             SetField(f, m, Offset(&PBRMaterial::RoughnessFactor), .4f);
             SetField(f, m, Nested<Anisotropy>(&PBRMaterial::Anisotropy, &Anisotropy::Strength), .7f);
         }},
        {"transmission", PbrInput::Transmission, Nested<Transmission>(&PBRMaterial::Transmission, &Transmission::Factor), {.8f}, {.1f}, [](Fixture &f, state::Entity m) {
             SetField(f, m, Offset(&PBRMaterial::MetallicFactor), 0.f);
         }},
        {"thickness", PbrInput::Thickness, Nested<Volume>(&PBRMaterial::Volume, &Volume::ThicknessFactor), {.5f}, {2.f}, [](Fixture &f, state::Entity m) {
             SetField(f, m, Nested<DiffuseTransmission>(&PBRMaterial::DiffuseTransmission, &DiffuseTransmission::Factor), .6f);
             SetField(f, m, Nested<Volume>(&PBRMaterial::Volume, &Volume::AttenuationDistance), .3f);
             SetField(f, m, Nested<Volume>(&PBRMaterial::Volume, &Volume::AttenuationColor), vec3{.3f, .6f, .9f});
         }},
        {"subsurface_weight", PbrInput::SubsurfaceWeight, Nested<OpenPbr>(&PBRMaterial::OpenPbr, &OpenPbr::SubsurfaceWeight), {.7f}, {.1f}, [](Fixture &f, state::Entity m) {
             SetField(f, m, Offset(&PBRMaterial::Model), SurfaceModel::OpenPbr);
             SetField(f, m, Nested<OpenPbr>(&PBRMaterial::OpenPbr, &OpenPbr::SubsurfaceColor), vec3{.9f, .2f, .1f});
         }},
        {"subsurface_color", PbrInput::SubsurfaceColor, Nested<OpenPbr>(&PBRMaterial::OpenPbr, &OpenPbr::SubsurfaceColor), {.9f, .3f, .2f}, {.2f, .4f, .9f}, [](Fixture &f, state::Entity m) {
             SetField(f, m, Offset(&PBRMaterial::Model), SurfaceModel::OpenPbr);
             SetField(f, m, Nested<OpenPbr>(&PBRMaterial::OpenPbr, &OpenPbr::SubsurfaceWeight), .8f);
         }},
        {"coat_color", PbrInput::CoatColor, Nested<OpenPbr>(&PBRMaterial::OpenPbr, &OpenPbr::CoatColor), {.9f, .5f, .2f}, {.3f, .7f, .9f}, [](Fixture &f, state::Entity m) {
             SetField(f, m, Offset(&PBRMaterial::Model), SurfaceModel::OpenPbr);
             SetField(f, m, Nested<Clearcoat>(&PBRMaterial::Clearcoat, &Clearcoat::Factor), 1.f);
         }},
    };
}
void MirrorFloor(Fixture &f) {
    const auto floor = MaterialCube(f, primitive::Plane{.HalfExtents = {4, 4}}, {0, 0, -1.01f});
    SetField(f, floor, Offset(&PBRMaterial::MetallicFactor), 1.f);
    SetField(f, floor, Offset(&PBRMaterial::RoughnessFactor), .05f);
    f.Do(action::UpdateOf<&ViewportDisplay::RayTracing, &RayTracingSettings::Enabled>(FirstViewport(f.R), true));
}
std::vector<std::byte> RayImage(Fixture &f) {
    const auto &image = Draw(f, 8).Targets.Screen->FinalColorImage;
    return ReadbackImageRgba8(f.R.Resources.get<const mtl::Context>(), image, 0, 0, image.Extent);
}
// Map cube coordinates to [0.25, 0.75] on every axis.
state::Entity PositionColor(GraphFixture &f, state::Entity m) {
    const auto multiply = f.Append(m, "multiply", {From("in1", f.Append(m, "position")), Literal("in2", .25f)});
    return f.Append(m, "add", {From("in1", multiply), Literal("in2", .5f)});
}
// Store PositionColor as tint on the requested domain.
GraphDescription TintCube(AttributeDomain domain) {
    return {primitive::Cube{}, {{"position"}, {"multiply", {Literal("in2", .25f)}}, {"add", {Literal("in2", .5f)}}, {KindOf<StoreNamedAttribute>, {Named("tint"), Set<&StoreNamedAttribute::Domain>(domain)}}}, {{1, 2, 0, "in1"}, {2, 3, 0, "in1"}, {3, 4, 1}, {0, 4, 0}}, 4};
}
struct TextureCase {
    const char *Name;
    PbrInput Input;
    const char *File;
    bool Color;
    std::function<void(Fixture &, state::Entity material, uint32_t slot)> Express;
    std::function<state::Entity(GraphFixture &, state::Entity material, ImageRead read)> Graph;
    std::function<void(Fixture &, state::Entity)> Setup{};
};
std::vector<TextureCase> TextureCases() {
    const auto slot_at = [](uint16_t field) { return [field](Fixture &f, state::Entity m, uint32_t slot) { SetField(f, m, field, slot); }; };
    const auto express_base_color = slot_at(Nested<TextureInfo>(&PBRMaterial::BaseColorTexture, &TextureInfo::Slot));
    const auto graph_base_color = [](GraphFixture &f, state::Entity m, ImageRead read) { return Image(f, m, read, mx::Type::Color3); };
    return {
        {"base_color", PbrInput::BaseColor, "NormalTangentTest_BaseColor.png", true, express_base_color, graph_base_color},
        {"normal", PbrInput::Normal, "NormalTangentTest_Normal.png", false,
         slot_at(Nested<TextureInfo>(&PBRMaterial::NormalTexture, &TextureInfo::Slot)), DecodedNormal},
        {"clearcoat_normal", PbrInput::ClearcoatNormal, "NormalTangentTest_Normal.png", false,
         slot_at(uint16_t(Nested<Clearcoat>(&PBRMaterial::Clearcoat, &Clearcoat::NormalTexture) + offsetof(TextureInfo, Slot))), DecodedNormal, [](Fixture &f, state::Entity m) { SetField(f, m, Nested<Clearcoat>(&PBRMaterial::Clearcoat, &Clearcoat::Factor), 1.f); }},
        {"occlusion", PbrInput::Occlusion, "NormalTangentTest_OcclusionRoughnessMetallic.png", false,
         [](Fixture &f, state::Entity m, uint32_t slot) {
             SetField(f, m, Offset(&PBRMaterial::OcclusionStrength), .5f);
             SetField(f, m, uint16_t(Offset(&PBRMaterial::OcclusionTexture) + offsetof(TextureInfo, Slot)), slot);
         },
         [](GraphFixture &f, state::Entity m, ImageRead read) {
             // Occlusion equals 1 + strength * (red - 1).
             const auto subtract = f.Append(m, "subtract", {From("in1", Image(f, m, read, mx::Type::Float)), Literal("in2", 1.f)});
             return f.Append(m, "add", {From("in1", f.Append(m, "multiply", {From("in1", subtract), Literal("in2", .5f)})), Literal("in2", 1.f)});
         }},
        {"blended base_color", PbrInput::BaseColor, "NormalTangentTest_BaseColor.png", true, express_base_color, graph_base_color, Blend},
    };
}

using Edit = std::function<void()>;
struct Built {
    state::Entity Material;
    Edit Change;
};
using Side = std::function<Built(GraphFixture &)>;
// Compare reference and graph images before and after matching edits and require the edit to change the image.
struct GraphEquivalence {
    std::string Name;
    Side Reference, Graphed;
    // Place a mirror floor to exercise reflected hits.
    bool Ray{};
    bool Recompile{};
    // Allow explicit texture gradients and automatic mip selection to round to adjacent levels in blended shading.
    int Tolerance{};
};

// Keep the material field distinct from the graph constant to detect use of the wrong input.
// Raster edits update the value block for the next pattern pass.
GraphEquivalence ConstantRow(std::string name, const ConstantCase &c, std::function<state::Entity(GraphFixture &)> scene, bool ray) {
    return {
        .Name = std::move(name),
        .Reference = [c, scene, ray](GraphFixture &f) {
            const auto material = scene(f);
            SetValue(f, material, c.Field, c.Value);
            return Built{material, ray ? Edit{} : Edit{[&f, material, c] { SetValue(f, material, c.Field, c.Other); }}}; },
        .Graphed = [c, scene, ray](GraphFixture &f) {
            const auto material = scene(f);
            SetValue(f, material, c.Field, c.Other);
            f.Do(AddMaterialGraph{material});
            const auto constant = Constant(f, material, c.Value);
            LinkInput(f, material, constant, c.Input);
            return Built{material, ray ? Edit{} : Edit{[&f, constant, c] { SetConstant(f, constant, "value", c.Other); }}}; },
        .Ray = ray,
    };
}
std::function<state::Entity(GraphFixture &)> CaseCube(std::function<void(Fixture &, state::Entity)> setup) {
    return [setup](GraphFixture &f) {
        const auto material = MaterialCube(f);
        if (setup) setup(f, material);
        return material;
    };
}
// In raster mode, also require the reference texture to change the image.
GraphEquivalence TextureRow(std::string name, const TextureCase &c, bool ray) {
    const auto cube = CaseCube(c.Setup);
    return {
        .Name = std::move(name),
        .Reference = [c, cube, ray](GraphFixture &f) {
            const auto material = cube(f);
            const auto plain = ray ? std::vector<std::byte>{} : f.Image();
            c.Express(f, material, ImageSlot(f, Textures / c.File));
            if (!ray) expect(f.Image() != plain);
            return Built{material, {}}; },
        .Graphed = [c, cube](GraphFixture &f) {
            const auto material = cube(f);
            const ImageRead read{AddImage(f, Textures / c.File), c.Color};
            f.Do(AddMaterialGraph{material});
            LinkInput(f, material, c.Graph(f, material, read), c.Input);
            return Built{material, {}}; },
        .Ray = ray,
        .Tolerance = int(std::string_view{c.Name}.starts_with("blended")),
    };
}
struct AlikeMaterials {
    const char *Stage;
    std::vector<std::string> Names;
    int Tolerance, RayTolerance{Tolerance};
};
const std::array<AlikeMaterials, 6> AlikeStages{{
    // Decode the same height field from normal maps with different layouts, scales and biases.
    {"external/usd-assets/test_assets/NormalsTextureBiasAndScale/NormalsTextureBiasAndScale.usda", {"RNormals", "RNormalsReversedX0BiasZ", "RNormalsReversedY"}, 2},
    // Compare glTF channel packing with independent textures and alternate channels.
    {"tests/fixtures/usd/materials.usda", {"PackedOrm", "SplitOrm"}, 0},
    {"tests/fixtures/usd/materials.usda", {"PackedOpacity", "SplitOpacity"}, 0},
    // Compare a tagged color with an equivalent texture tagged via ColorSpaceAPI.
    {"tests/fixtures/usd/materials.usda", {"ValueLinAp1", "TaggedLinAp1"}, 0},
    // The GPU texture transfer curve and CPU literal conversion can round a reflected pixel one code apart.
    {"tests/fixtures/usd/materials.usda", {"ValueSrgbP3", "TaggedSrgbP3"}, 0, 1},
    // Permute constant components using two matrix inputs.
    {"tests/fixtures/usd/materials.usda", {"PlainColor", "TurnedColor"}, 0},
}};
void LoadText(Fixture &, const std::filesystem::path &, std::string_view);

void AssignToMeshes(Fixture &f, state::Entity material) {
    for (const auto mesh : SortedEntities(f.R.view<const EvaluatedMesh>())) f.Do(action::object::SetMaterialAssignment{0u, material, mesh});
}

std::vector<GraphEquivalence> GraphEquivalences() {
    std::vector<GraphEquivalence> rows;
    for (const auto &c : ConstantCases()) rows.push_back(ConstantRow(std::format("constant {}", c.Name), c, CaseCube(c.Setup), false));
    // Use a fullscreen blended cube to check two fragments per pixel.
    rows.push_back(ConstantRow("constant double-sided blended base_color", ConstantCases().front(), [](GraphFixture &f) {
        const auto material = MaterialCube(f);
        Blend(f, material);
        SetField(f, material, Offset(&PBRMaterial::DoubleSided), 1u);
        f.Do(action::UpdateOf<&Transform::S>(action::OnActive{}, vec3{6.f}));
        return material; }, false));
    rows.push_back(ConstantRow("constant sphere base_color", ConstantCases().front(), [](GraphFixture &f) {
        const auto material = MaterialCube(f, primitive::UVSphere{});
        f.Do(action::view::ZoomViewCamera{FirstViewport(f.R), .2f});
        f.Do(action::object::ShadeSelected{ShadeMode::Smooth});
        SetField(f, material, Offset(&PBRMaterial::RoughnessFactor), .4f);
        return material; }, false));
    const auto textures = TextureCases();
    for (const auto &c : textures) rows.push_back(TextureRow(std::format("texture {}", c.Name), c, false));
    // A named UV read uses the same minification gradients as the default texture coordinates.
    const auto tiled = [](bool named, bool blend) -> Side {
        return [=](GraphFixture &f) {
            auto source = primitive::CreateMesh(primitive::Cube{}, true);
            auto uv = source.Attrs.Custom.front();
            for (auto &word : uv.Words) word = std::bit_cast<uint32_t>(64.f * std::bit_cast<float>(word));
            source.Attrs.Custom.front().Words = uv.Words;
            uv.Name = AttributeNameOf("st4");
            source.Attrs.Custom.push_back(std::move(uv));
            f.AddSourced(std::move(source));
            const auto material = ActiveMaterial(f);
            if (blend) Blend(f, material);
            f.Do(AddMaterialGraph{material});
            const auto texture = Image(f, material, {AddImage(f, Textures / "NormalTangentTest_BaseColor.png"), true}, mx::Type::Color3);
            if (named) {
                const auto coordinates = f.Append(material, "geompropvalue", {Text("geomprop", "st4"), Literal("default", vec2{})});
                f.Do(Link{material, coordinates, f.Out(coordinates), texture, f.OpSocket(texture, "texcoord")});
            }
            LinkInput(f, material, texture, PbrInput::BaseColor);
            return Built{material, {}};
        };
    };
    rows.push_back({.Name = "minified named UV texture", .Reference = tiled(false, false), .Graphed = tiled(true, false), .Tolerance = 2});
    rows.push_back({.Name = "ray minified named UV texture", .Reference = tiled(false, false), .Graphed = tiled(true, false), .Ray = true, .Tolerance = 2});
    rows.push_back({.Name = "blended minified named UV texture", .Reference = tiled(false, true), .Graphed = tiled(true, true), .Tolerance = 2});
    // A one-cell offset and swapped colors should cancel even after changing tiling.
    // Expect image changes only where UVs vary.
    const auto checkerboard = [](vec3 color1, vec3 color2, vec2 offset) -> Side {
        return [=](GraphFixture &f) {
            const auto material = MaterialCube(f);
            f.Do(AddMaterialGraph{material});
            const auto node = f.Append(material, "checkerboard", {Literal("uvoffset", offset)});
            for (const auto &[input, color] : {std::pair{"color1", color1}, std::pair{"color2", color2}}) SetConstant(f, node, input, {color.x, color.y, color.z});
            LinkInput(f, material, node, PbrInput::BaseColor);
            return Built{material, [&f, node] { SetLiteral(f, node, "uvtiling", vec2{3.f, 2.f}); }};
        };
    };
    rows.push_back({.Name = "checkerboard base_color", .Reference = checkerboard({.9f, .6f, .2f}, {.1f, .2f, .5f}, {0.f, 0.f}), .Graphed = checkerboard({.1f, .2f, .5f}, {.9f, .6f, .2f}, {1.f, 0.f})});
    // Check graph shading at reflected hits with distinct fallback field values.
    // Only the first reflected surface evaluates the graph and the far side of blended geometry uses stored inputs.
    auto ray_cases = ConstantCases();
    ray_cases.push_back({"glass thickness", PbrInput::Thickness, Nested<Volume>(&PBRMaterial::Volume, &Volume::ThicknessFactor), {.5f}, {2.f}, [](Fixture &f, state::Entity m) {
                             SetField(f, m, Nested<Transmission>(&PBRMaterial::Transmission, &Transmission::Factor), 1.f);
                             SetField(f, m, Nested<Volume>(&PBRMaterial::Volume, &Volume::AttenuationDistance), .3f);
                             SetField(f, m, Nested<Volume>(&PBRMaterial::Volume, &Volume::AttenuationColor), vec3{.3f, .6f, .9f});
                         }});
    for (const auto &c : ray_cases) {
        if (!std::string_view{c.Name}.starts_with("blended")) rows.push_back(ConstantRow(std::format("ray constant {}", c.Name), c, CaseCube(c.Setup), true));
    }
    rows.push_back(TextureRow("ray texture base_color", textures.front(), true));
    // Use a single blended plane per camera ray for transmission.
    rows.push_back(ConstantRow("ray blended transmission", {"roughness", PbrInput::Roughness, Offset(&PBRMaterial::RoughnessFactor), {.35f}, {.9f}}, [](GraphFixture &f) {
        const auto material = MaterialCube(f, primitive::Plane{.HalfExtents = {1.5f, 1.5f}}, {0, 0, .5f});
        Blend(f, material);
        SetField(f, material, Nested<Transmission>(&PBRMaterial::Transmission, &Transmission::Factor), .7f);
        return material; }, true));
    // Enclose the camera and cube in glass to force ray shading of the cube inside a medium.
    rows.push_back(ConstantRow("ray opaque layer", ConstantCases().front(), [](GraphFixture &f) {
        const auto material = MaterialCube(f);
        const auto glass = MaterialCube(f, primitive::Cube{.HalfExtents = {40, 40, 40}});
        SetField(f, glass, Nested<Transmission>(&PBRMaterial::Transmission, &Transmission::Factor), 1.f);
        SetField(f, glass, Nested<Volume>(&PBRMaterial::Volume, &Volume::ThicknessFactor), 1.f);
        SetField(f, glass, Offset(&PBRMaterial::RoughnessFactor), 0.f);
        SetField(f, glass, Offset(&PBRMaterial::DoubleSided), 1u);
        return material; }, true));
    rows.push_back(ConstantRow("ray nested glass", {"attenuation", PbrInput::AttenuationColor, Nested<Volume>(&PBRMaterial::Volume, &Volume::AttenuationColor), {.25f, .5f, 1.f}, {1.f, .5f, .25f}}, [](GraphFixture &f) {
        MaterialCube(f);
        const auto shell = [&](float radius) {
            const auto m = MaterialCube(f, primitive::Cube{.HalfExtents = vec3(radius)});
            SetField(f, m, Nested<Transmission>(&PBRMaterial::Transmission, &Transmission::Factor), 1.f);
            SetField(f, m, Nested<Volume>(&PBRMaterial::Volume, &Volume::ThicknessFactor), 1.f);
            SetField(f, m, Nested<Volume>(&PBRMaterial::Volume, &Volume::AttenuationDistance), 10.f);
            return m;
        };
        shell(40);
        return shell(20); }, true));
    // Compare stored vertex and corner attributes with direct evaluation at pixels, transparent fragments and ray hits after upstream edits.
    // Also recompile the opaque vertex case.
    for (const auto domain : {AttributeDomain::Vertex, AttributeDomain::Corner}) {
        for (const std::string_view mode : {"opaque", "blended", "ray"}) {
            const auto scene = [domain, mode](GraphFixture &f) {
                const auto built = Build(f, TintCube(domain));
                MaterialView(f);
                f.Do(action::object::AddMaterial{0u, built.Mesh});
                const auto material = NewestMaterial(f);
                if (mode == "blended") Blend(f, material);
                f.Do(AddMaterialGraph{material});
                return std::pair{built, material};
            };
            const Side computed = [scene](GraphFixture &f) {
                const auto material = scene(f).second;
                const auto color = PositionColor(f, material);
                LinkInput(f, material, color, PbrInput::BaseColor);
                return Built{material, [&f, color] { SetLiteral(f, color, "in2", .4f); }};
            };
            const Side read = [scene](GraphFixture &f) {
                const auto [built, material] = scene(f);
                LinkInput(f, material, f.Append(material, "geompropvalue", {Literal("default", vec3{}), Text("geomprop", "tint")}), PbrInput::BaseColor);
                return Built{material, [&f, built] { SetLiteral(f, built.Nodes[3], "in2", .4f); }};
            };
            rows.push_back({
                .Name = std::format("attribute {} {}", domain == AttributeDomain::Vertex ? "vertex" : "corner", mode),
                .Reference = computed,
                .Graphed = read,
                .Ray = mode == "ray",
                .Recompile = domain == AttributeDomain::Vertex && mode == "opaque",
            });
        }
    }
    const auto imported = [](std::string_view text) -> Side {
        return [text](GraphFixture &f) {
            MaterialCube(f);
            LoadText(f, f.P->History.Dir / "surface.mtlx", text);
            const auto material = NewestMaterial(f);
            AssignToMeshes(f, material);
            return Built{material, {}};
        };
    };
    rows.push_back({.Name = "metallic base", .Reference = imported(R"(<materialx version="1.39">
          <gltf_pbr name="s" type="surfaceshader"><input name="base_color" type="color3" value="0.7,0.12,0.05"/><input name="roughness" type="float" value="0.4"/><input name="metallic" type="float" value="0.3"/></gltf_pbr>
          <surfacematerial name="Wide" type="material"><input name="surfaceshader" type="surfaceshader" nodename="s"/></surfacematerial>
        </materialx>)"),
                    .Graphed = imported(R"(<materialx version="1.39">
          <constant name="paint" type="color3"><input name="value" type="color3" value="0.7,0.12,0.05"/></constant>
          <roughness_anisotropy name="width" type="vector2"><input name="roughness" type="float" value="0.4"/></roughness_anisotropy>
          <oren_nayar_diffuse_bsdf name="matte" type="BSDF"><input name="color" type="color3" nodename="paint"/></oren_nayar_diffuse_bsdf>
          <generalized_schlick_bsdf name="gloss" type="BSDF"><input name="color0" type="color3" value="0.04,0.04,0.04"/><input name="roughness" type="vector2" nodename="width"/></generalized_schlick_bsdf>
          <layer name="dielectric" type="BSDF"><input name="top" type="BSDF" nodename="gloss"/><input name="base" type="BSDF" nodename="matte"/></layer>
          <generalized_schlick_bsdf name="metal" type="BSDF"><input name="color0" type="color3" nodename="paint"/><input name="roughness" type="vector2" nodename="width"/></generalized_schlick_bsdf>
          <mix name="all" type="BSDF"><input name="fg" type="BSDF" nodename="metal"/><input name="bg" type="BSDF" nodename="dielectric"/><input name="mix" type="float" value="0.3"/></mix>
          <surface name="s" type="surfaceshader"><input name="bsdf" type="BSDF" nodename="all"/></surface>
          <surfacematerial name="Wide" type="material"><input name="surfaceshader" type="surfaceshader" nodename="s"/></surfacematerial>
        </materialx>)"),
                    .Tolerance = 1});
    // Compare each material with the first on the cube and stage objects in raster and ray-traced views.
    for (const auto &alike : AlikeStages) {
        const auto drawn = [&alike](std::string name) -> Side {
            return [path = std::filesystem::path{MESHEDITOR_SOURCE_DIR} / alike.Stage, name](GraphFixture &f) {
                MaterialCube(f);
                f.Do(action::io::Load{path});
                const auto material = *std::ranges::find_if(f.R.view<const Material>(), [&](state::Entity e) { return f.R.get<const Material>(e).Name == name; });
                AssignToMeshes(f, material);
                return Built{material, {}};
            };
        };
        for (const auto &name : alike.Names | std::views::drop(1)) {
            for (const bool ray : {false, true}) rows.push_back({.Name = std::format("{}{} as {}", ray ? "ray " : "", name, alike.Names.front()), .Reference = drawn(alike.Names.front()), .Graphed = drawn(name), .Ray = ray, .Tolerance = ray ? alike.RayTolerance : alike.Tolerance});
        }
    }
    return rows;
}
int Difference(std::span<const std::byte> a, std::span<const std::byte> b) {
    int largest = 0;
    for (size_t i = 0; i < a.size(); ++i) largest = std::max(largest, std::abs(int(a[i]) - int(b[i])));
    return largest;
}
void Equivalences(GraphFixture &f) {
    for (const auto &row : GraphEquivalences()) {
        boost::ut::test(std::format("material graph {}", row.Name)) = [&row, &f] {
            const auto shown = [&row, &f](std::string_view name, const Side &side) {
                const Scratch scratch{f, std::format("{}-{}", row.Name, name)};
                const auto [material, edit] = side(f);
                if (row.Ray) MirrorFloor(f);
                std::vector<std::vector<std::byte>> shown;
                const auto show = [&] {
                    const auto image = row.Ray ? RayImage(f) : f.Image();
                    if (row.Recompile) {
                        f.R.Resources.get<FrameState>().RecompileShaders = true;
                        expect(f.Image() == image);
                    }
                    shown.push_back(image);
                };
                show();
                if (edit) {
                    // Restoring a default can reuse the parent, so return to the saved node explicitly.
                    const auto before = *f.P->History.Present;
                    edit();
                    show();
                    if (!row.Ray) {
                        f.Navigate(before);
                        expect(f.Image() == shown.front()) << name;
                    }
                }
                return shown;
            };
            const auto reference = shown("reference", row.Reference), graphed = shown("graphed", row.Graphed);
            const auto within = [&row](const std::vector<std::byte> &a, const std::vector<std::byte> &b) { return a.size() == b.size() && Difference(a, b) <= row.Tolerance; };
            expect(std::ranges::equal(graphed, reference, within));
            if (reference.size() == 2u) expect(reference[1] != reference[0]);
        };
    }
}

state::Entity ImageNamed(const Fixture &f, std::string_view file) {
    for (const auto [e, image] : f.R.view<const ::Image>().each())
        if (image.Name == file) return e;
    return state::Null;
}
// Require identical input and texture reports on replay.
std::vector<std::string> LoadReporting(Fixture &f, const std::filesystem::path &path) {
    expect(project::Do(*f.P, action::MakeAction(action::io::Load{path})).has_value());
    auto &messages = f.R.Resources.get<action::Errors>().Messages;
    const auto reported = std::exchange(messages, {});
    std::string why;
    expect(f.P->Audit(why));
    messages.clear();
    return reported;
}
void LoadText(Fixture &f, const std::filesystem::path &path, std::string_view text) {
    expect(File::WriteAtomic(path, std::as_bytes(std::span{text})).has_value());
    expect(LoadReporting(f, path).empty());
}
// Reload the exported MaterialX document and compare its contents and primvar names.
// Assign it to each mesh's first primitive and return the material or none on write failure.
std::optional<state::Entity> LoadMaterialX(GraphFixture &f, const std::filesystem::path &dir, const Fixture &source, state::Entity source_material) {
    const auto text = WriteMaterialX(source.R, source_material);
    expect(text.has_value());
    if (!text) return {};
    LoadText(f, dir / "material.mtlx", *text);
    const auto material = NewestMaterial(f);
    AssignToMeshes(f, material);
    const auto document = MaterialXOf(f.R, material, f.R.Resources.get<const MaterialRecords>().GetSpan<PBRMaterial>()[MaterialIndexOf(f.R, material)]);
    const auto rewritten = WriteMaterialX(f.R, material);
    expect(document.has_value() && rewritten.has_value());
    if (!document || !rewritten) return material;
    LoadText(f, dir / "again.mtlx", *rewritten);
    const auto again = NewestMaterial(f);
    expect(again != material && MaterialXOf(f.R, again, f.R.Resources.get<const MaterialRecords>().GetSpan<PBRMaterial>()[MaterialIndexOf(f.R, again)]) == document);
    return material;
}

// Use a hidden bottle copy to test shared materials with unique UVs for each point on both meshes.
state::Entity MaterialBottles(Fixture &f) {
    MaterialView(f);
    f.Do(action::io::LoadGltf{std::filesystem::path{MESHEDITOR_SOURCE_DIR} / "external/glTF-Sample-Assets/Models/WaterBottle/glTF/WaterBottle.gltf"});
    const auto mesh = *f.R.view<const EvaluatedMesh>().begin();
    const auto object = *std::ranges::find_if(f.R.view<const ObjectGeometry>(), [&](state::Entity e) { return f.R.get<const ObjectGeometry>(e).Entity == mesh; });
    f.Do(action::UpdateOf<&Transform::S>(object, vec3{8.f}));
    f.Do(action::object::AddMaterial{0u, mesh});
    const auto material = NewestMaterial(f);
    f.Do(action::selection::Select{object});
    f.Do(action::object::Duplicate{});
    f.Do(action::object::SetVisible{false});
    return material;
}
struct ExportCase {
    std::string Name;
    std::function<void(Fixture &, state::Entity)> Values;
    std::function<void(GraphFixture &, state::Entity)> Graph;
    // Expect one shared bake for mesh-independent inputs and one bake per mesh otherwise.
    uint32_t Copies{1u};
    std::function<state::Entity(GraphFixture &)> Scene{MaterialBottles};
    // Restore values absent from gltf_pbr after loading the document.
    std::function<void(Fixture &, state::Entity)> Setup{};
    // Exclude OpenPBR-only inputs from glTF expectations.
    bool Gltf{true};
};
std::vector<ExportCase> ExportCases() {
    std::vector<ExportCase> cases;
    for (const auto &c : ConstantCases()) {
        cases.push_back({.Name = c.Name, .Values = [c](Fixture &f, state::Entity m) {
                             if (c.Setup) c.Setup(f, m);
                             SetValue(f, m, c.Field, c.Other); }, .Graph = [c](GraphFixture &f, state::Entity m) { LinkInput(f, m, Constant(f, m, c.Value), c.Input); }, .Setup = c.Setup, .Gltf = !SurfaceInputName(c.Input, SurfaceModel::Gltf).empty()});
    }
    const auto textures = [](Fixture &f, state::Entity) {
        AddImage(f, Textures / "NormalTangentTest_BaseColor.png");
        AddImage(f, Textures / "NormalTangentTest_Normal.png");
    };
    cases.push_back({.Name = "vector displacement", .Graph = [](GraphFixture &f, state::Entity m) {
                         LinkInput(f, m, f.Append(m, "constant", {Literal("value", vec3{.001f, 0, .005f})}), PbrInput::Displacement);
                     },
                     .Gltf = false});
    cases.push_back({"position base_color", {}, [](GraphFixture &f, state::Entity m) { LinkInput(f, m, PositionColor(f, m), PbrInput::BaseColor); }, 2u});
    cases.push_back({"image emissive", textures, [](GraphFixture &f, state::Entity m) {
                         LinkInput(f, m, Image(f, m, {ImageNamed(f, "NormalTangentTest_BaseColor.png"), true}, mx::Type::Color3), PbrInput::Emissive);
                     }});
    cases.push_back({"image normal", textures, [](GraphFixture &f, state::Entity m) {
                         LinkInput(f, m, DecodedNormal(f, m, {ImageNamed(f, "NormalTangentTest_Normal.png")}), PbrInput::Normal);
                     }});
    cases.push_back({.Name = "rotated normal texture", .Values = [](Fixture &f, state::Entity m) {
                         SetField(f, m, uint16_t(Offset(&PBRMaterial::NormalTexture) + offsetof(TextureInfo, Slot)), ImageSlot(f, Textures / "NormalTangentTest_Normal.png"));
                         SetField(f, m, uint16_t(Offset(&PBRMaterial::NormalTexture) + offsetof(TextureInfo, UvRotation)), 0.85f);
                     },
                     .Copies = 0u});
    cases.push_back({"layered", textures, [](GraphFixture &f, state::Entity m) {
                         LinkInput(f, m, PositionColor(f, m), PbrInput::BaseColor);
                         LinkInput(f, m, f.Append(m, "noise3d", {Literal("amplitude", .5f)}), PbrInput::Roughness);
                         LinkInput(f, m, Image(f, m, {ImageNamed(f, "NormalTangentTest_BaseColor.png"), true}, mx::Type::Color3), PbrInput::Emissive);
                         LinkInput(f, m, DecodedNormal(f, m, {ImageNamed(f, "NormalTangentTest_Normal.png")}), PbrInput::Normal);
                     },
                     2u});
    // Check per-mesh texel sampling of named vertex and corner attributes.
    for (const auto domain : {AttributeDomain::Vertex, AttributeDomain::Corner}) {
        cases.push_back({
            .Name = std::format("attribute {}", domain == AttributeDomain::Vertex ? "vertex" : "corner"),
            .Graph = [](GraphFixture &f, state::Entity m) { LinkInput(f, m, f.Append(m, "geompropvalue", {Literal("default", vec3{}), Text("geomprop", "tint")}), PbrInput::BaseColor); },
            .Copies = 2u,
            .Scene = [domain](GraphFixture &f) {
                const auto material = MaterialBottles(f);
                for (const auto mesh : SortedEntities(f.R.view<const EvaluatedMesh>())) {
                    const auto source = f.Node(mesh, 0u);
                    const auto add = PositionColor(f, mesh);
                    const auto store = f.Append(mesh, KindOf<StoreNamedAttribute>, {Named("tint"), Set<&StoreNamedAttribute::Domain>(domain)});
                    f.Do(Link{mesh, source, f.Out(source), store, 0u});
                    f.Do(Link{mesh, add, f.Out(add), store, 1u});
                    f.Do(action::nodes::SetDisplay{mesh, store});
                }
                return material; },
        });
    }
    cases.push_back({
        .Name = "unbaked base_color",
        .Values = [](Fixture &f, state::Entity m) { SetValue(f, m, Offset(&PBRMaterial::BaseColorFactor), {.2f, .5f, .8f}); },
        .Graph = [](GraphFixture &f, state::Entity m) { LinkInput(f, m, Constant(f, m, {.2f, .5f, .8f}), PbrInput::BaseColor); },
        .Copies = 0u,
        .Scene = [](GraphFixture &f) {
            f.AddSourced({.Data = primitive::CreateMesh(primitive::Cube{}).Data, .FlatShaded = true});
            return ActiveMaterial(f); },
    });
    // Check repacking of scalar textures from separate images or alternate channels.
    const auto materials = std::filesystem::path{MESHEDITOR_SOURCE_DIR} / "tests/fixtures/usd/materials";
    const auto read = [](Fixture &f, state::Entity m, uint16_t field, uint32_t slot, ColorChannel channel) {
        SetField(f, m, uint16_t(field + offsetof(TextureChannel, Texture) + offsetof(TextureInfo, Slot)), slot);
        SetField(f, m, uint16_t(field + offsetof(TextureChannel, Channel)), channel);
    };
    cases.push_back({.Name = "split metallic roughness occlusion clearcoat", .Values = [=](Fixture &f, state::Entity m) {
                         const auto rotated = ImageSlot(f, materials / "orm_rotated.png");
                         read(f, m, Offset(&PBRMaterial::MetallicTexture), rotated, ColorChannel::Green);
                         read(f, m, Offset(&PBRMaterial::RoughnessTexture), rotated, ColorChannel::Red);
                         read(f, m, Offset(&PBRMaterial::OcclusionTexture), rotated, ColorChannel::Blue);
                         SetField(f, m, Nested<Clearcoat>(&PBRMaterial::Clearcoat, &Clearcoat::Factor), 1.f);
                         read(f, m, Nested<Clearcoat>(&PBRMaterial::Clearcoat, &Clearcoat::Texture), rotated, ColorChannel::Blue);
                         read(f, m, Nested<Clearcoat>(&PBRMaterial::Clearcoat, &Clearcoat::RoughnessTexture), rotated, ColorChannel::Red); }, .Copies = 0u});
    cases.push_back({.Name = "split opacity", .Values = [=](Fixture &f, state::Entity m) {
                         Blend(f, m);
                         SetField(f, m, uint16_t(Offset(&PBRMaterial::BaseColorTexture) + offsetof(TextureInfo, Slot)), ImageSlot(f, materials / "color_alpha.png"));
                         read(f, m, Offset(&PBRMaterial::OpacityTexture), ImageSlot(f, materials / "orm.png"), ColorChannel::Red); }, .Copies = 0u});
    return cases;
}

// Return sorted unused material names excluding the imported glTF default.
std::vector<std::string> UndrawnMaterials(Fixture &f) {
    std::set<uint32_t> drawn;
    for (const auto mesh : f.R.view<const EvaluatedMesh>()) {
        for (const auto index : f.Store().Arenas().PrimitiveMaterials.Get(f.Store().Get(GetMesh(f.R, mesh).GetStoreId()).PrimitiveMaterials)) drawn.insert(index);
    }
    std::vector<std::string> names;
    for (const auto [e, material] : f.R.view<const Material>().each()) {
        const auto *meta = f.R.try_get<const gltf::MaterialSourceMeta>(e);
        if (!drawn.contains(material.Index) && !(meta && meta->ImplicitDefault)) names.push_back(material.Name);
    }
    std::ranges::sort(names);
    return names;
}
// Allow four levels of image error after glTF baking and require reports for unsupported inputs.
// Export the original alongside baked materials only for unbaked users and check for newly unused materials.
// Require the same image after MaterialX round-trip.
void ExportRoundTrips(GraphFixture &f, GraphFixture &g, GraphFixture &h) {
    for (const auto &c : ExportCases()) {
        boost::ut::test(std::format("material graph export {}", c.Name)) = [&c, &f, &g, &h] {
            const Scratch scratch{f, std::format("export-{}", c.Name)};
            const auto material = c.Scene(f);
            const auto plain = f.Image();
            if (c.Values) c.Values(f, material);
            if (c.Graph) {
                f.Do(AddMaterialGraph{material});
                c.Graph(f, material);
            }
            const auto image = f.Image();
            expect(image != plain);
            const auto path = scratch.Dir.Path / "export.gltf";
            action::io::Apply(f.R, action::io::SaveGltf{path, 256u});
            const auto &messages = f.R.Resources.get<action::Errors>().Messages;
            if (c.Gltf) {
                // Report meshes without UVs and export their stored material values.
                expect(std::ranges::all_of(messages, [](const std::string &message) { return message.contains("has no texture coordinates"); }));
                const Scratch read_scratch{g, std::format("export-{}-gltf", c.Name)};
                MaterialView(g);
                g.Do(action::io::LoadGltf{path});
                expect(Difference(image, g.Image()) <= 4);
                const auto copy = f.R.get<const Material>(material).Name + "_";
                uint32_t copies = 0;
                for (const auto [e, read] : g.R.view<const Material>().each()) copies += read.Name.starts_with(copy);
                expect(copies == c.Copies);
                expect(UndrawnMaterials(g) == UndrawnMaterials(f));
            } else {
                expect(std::ranges::any_of(messages, [](const std::string &message) { return message.contains("which glTF does not hold"); }));
            }
            const Scratch document_scratch{h, std::format("export-{}-mtlx", c.Name)};
            c.Scene(h);
            const auto loaded = LoadMaterialX(h, document_scratch.Dir.Path, f, material);
            if (!loaded) return;
            if (c.Setup) c.Setup(h, *loaded);
            expect(h.Image() == image);
        };
    }
}
void ReadExported(GraphFixture &f, state::Entity material, GraphFixture &h, const std::filesystem::path &document) {
    action::io::Apply(f.R, action::io::SaveMaterialX{material, document});
    MaterialCube(h);
    expect(LoadReporting(h, document).empty());
    AssignToMeshes(h, NewestMaterial(h));
}
// A surface draws the images its ops hold after edits, undo, grouping, a reopen and export.
void OpImages(GraphFixture &f, GraphFixture &h) {
    boost::ut::test("material op images") = [&f, &h] {
        const Scratch scratch{f, "op-images"};
        const auto m = MaterialCube(f);
        const auto color = AddImage(f, Textures / "NormalTangentTest_BaseColor.png"), other = AddImage(f, Textures / "NormalTangentTest_Normal.png");
        f.Do(AddMaterialGraph{m});
        const auto plain = f.Image();
        LinkInput(f, m, Image(f, m, {color, true}, mx::Type::Color3), PbrInput::BaseColor);
        const auto direct = f.Image();
        expect(direct != plain);
        const auto source = f.Append(m, "documentimage");
        f.Do(OpInputOf(source, "in", ImageRead{color, true}));
        const auto blur = f.Append(m, "blur", {From("in", source), Literal("size", 0.f)});
        ShowImage(f, m, blur, f.Out(blur));
        // Both ops pass the document's image through.
        expect(f.Image() == direct);
        f.CheckEnd();
        SetLiteral(f, blur, "size", .01f);
        const auto blurred = f.Image();
        expect(blurred != direct && blurred != plain && !f.Fault(source) && !f.Fault(blur));
        // A frame without an edit keeps the images.
        const auto cooked = f.R.Resources.get<const CookCount>().Images, revision = MaterialsRevision(f.R);
        for (int frame = 0; frame < 3; ++frame) f.P->Frame();
        expect(f.R.Resources.get<const CookCount>().Images == cooked && MaterialsRevision(f.R) == revision);
        f.CheckEnd();
        f.Undo();
        expect(f.Image() == direct);
        f.Redo();
        expect(f.Image() == blurred);
        f.Do(OpInputOf(source, "in", ImageRead{other, true}));
        expect(f.Image() != blurred);
        f.Undo();
        f.Do(action::nodes::Collapse{m, {source, blur}});
        expect(f.Image() == blurred);
        f.CheckEnd();
        f.Reopen(scratch.Dir.Path / "other");
        // A reopened project has the default view.
        MaterialView(f);
        expect(f.Image() == blurred);

        const Scratch read{h, "op-images-mtlx"};
        ReadExported(f, m, h, scratch.Dir.Path / "material.mtlx");
        expect(Difference(h.Image(), blurred) <= 1);
    };
    boost::ut::test("material op keyed image") = [&f] {
        const Scratch scratch{f, "op-keyed-image"};
        const auto m = MaterialCube(f);
        const auto color = AddImage(f, Textures / "NormalTangentTest_BaseColor.png"), other = AddImage(f, Textures / "NormalTangentTest_Normal.png");
        f.Do(AddMaterialGraph{m});
        const auto blur = f.Append(m, "blur", {Literal("size", .1f)});
        ShowImage(f, m, blur, f.Out(blur));
        const auto drawn = [&](state::Entity image) {
            f.Do(OpInputOf(blur, "in", ImageRead{image, true}));
            return f.Image();
        };
        const auto second = drawn(other), first = drawn(color);
        expect(first != second);
        const auto key = [&] { f.Do(action::animation::InsertKey{{blur, InputTarget(f.OpSocket(blur, "in"), mx::Type::Filename)}}); };
        key();
        expect(f.Image() == first);
        f.Do(action::timeline::SetFrame{10});
        f.Do(OpInputOf(blur, "in", ImageRead{other, true}));
        key();
        expect(f.Image() == second);
        f.Do(action::timeline::SetFrame{1});
        expect(f.Image() == first);
    };
}
} // namespace

bool FirstStronger(std::span<const std::byte> pixels) {
    uint64_t first = 0, third = 0;
    for (size_t i = 0; i + 4u <= pixels.size(); i += 4u) {
        first += uint8_t(pixels[i]);
        third += uint8_t(pixels[i + 2u]);
    }
    return first > third;
}
float MeanDifference(std::span<const std::byte> a, std::span<const std::byte> b) {
    uint64_t sum = 0;
    for (size_t i = 0; i < a.size(); ++i) sum += uint64_t(std::abs(int(a[i]) - int(b[i])));
    return float(sum) / float(a.size());
}
// Return the UI preview of a material or the first output of a node at the given path.
std::vector<std::byte> PreviewImage(Fixture &f, state::Entity material, std::span<const state::Entity> path = {}) {
    f.P->Settle();
    const mtl::Texture *image{};
    // Wait for preview pipelines to compile before drawing.
    for (int frame = 0; frame < 8; frame += image != nullptr) {
        image = ShowMaterialPreview(f.R, material, path, {96u, 96u});
        SubmitViewports(f.R);
        WaitForRender(f.R);
    }
    return ReadbackImageRgba8(f.R.Resources.get<const mtl::Context>(), *image, 0, 0, image->Extent);
}
// Check distinct shapes and material edits while preserving document bytes, sampler anisotropy and replay.
// Preview shapes lack named attributes and must use the read's default.
void MaterialPreviews(GraphFixture &f) {
    boost::ut::test("material preview") = [&f] {
        const Scratch scratch{f, "preview"};
        const auto material = MaterialCube(f);
        SetField(f, material, Offset(&PBRMaterial::BaseColorFactor), vec4{.9f, .1f, .1f, 1.f});
        std::vector<std::vector<std::byte>> shapes;
        for (const auto shape : field::EnumValues<PreviewShape>) {
            f.Do(action::UpdateOf<&MaterialPreview::Shape>(material, shape));
            f.P->Settle();
            const auto document = f.P->History.MaterializeLive();
            shapes.push_back(PreviewImage(f, material));
            expect(f.P->History.MaterializeLive() == document);
            // Viewport bytes start with blue even for this red material.
            expect(!FirstStronger(shapes.back()));
        }
        for (size_t a = 0; a < shapes.size(); ++a)
            for (size_t b = a + 1u; b < shapes.size(); ++b) expect(shapes[a] != shapes[b]);
        SetField(f, material, Offset(&PBRMaterial::BaseColorFactor), vec4{.1f, .1f, .9f, 1.f});
        expect(FirstStronger(PreviewImage(f, material)));
        const auto dome = f.Add(action::object::AddLight{std::make_unique<ObjectCreateInfo>(), LightType::Dome});
        f.Do(action::UpdateOf<&SceneLight::Intensity>(dome, 20.f));
        f.Do(action::UpdateOf<&SceneLight::Color>(dome, vec3{1, 0, 0}));
        expect(FirstStronger(PreviewImage(f, material)));
        f.Do(action::UpdateOf<&MaterialPreview::World>(material, true));
        expect(!FirstStronger(PreviewImage(f, material)));
        f.Do(action::UpdateOf<&SceneLight::Color>(dome, vec3{0, 0, 1}));
        expect(FirstStronger(PreviewImage(f, material)));
        const auto built = Build(f, TintCube(AttributeDomain::Vertex));
        MaterialView(f);
        f.Do(action::object::AddMaterial{0u, built.Mesh});
        const auto graphed = NewestMaterial(f);
        f.Do(AddMaterialGraph{graphed});
        const auto read = f.Append(graphed, "geompropvalue", {Literal("default", vec3{.1f, .2f, .9f}), Text("geomprop", "tint")});
        LinkInput(f, graphed, read, PbrInput::BaseColor);
        f.Image();
        const auto anisotropy = f.R.Resources.get<const ActiveSamplerAnisotropy>().Value;
        expect(FirstStronger(PreviewImage(f, graphed)));
        SetLiteral(f, read, "default", vec3{.9f, .2f, .1f});
        expect(!FirstStronger(PreviewImage(f, graphed)));
        expect(f.R.Resources.get<const ActiveSamplerAnisotropy>().Value == anisotropy);
        f.Audit();
        f.ValidateReplay();
    };
}
// Check sRGB output at the center for scalar gray and the first three vector components as RGB.
// Unsupported outputs skip the node preview.
void ValuePreviews(GraphFixture &f) {
    struct Value {
        mx::Type Type;
        std::vector<uint32_t> Words;
        vec3 Color;
    };
    const auto floats = [](std::initializer_list<float> values) { return values | std::views::transform([](float v) { return std::bit_cast<uint32_t>(v); }) | std::ranges::to<std::vector>(); };
    const std::vector<Value> values{
        {mx::Type::Float, floats({.5f}), vec3{.5f}},
        {mx::Type::Integer, {1u}, vec3{1.f}},
        {mx::Type::Boolean, {1u}, vec3{1.f}},
        {mx::Type::Vector2, floats({.2f, .7f}), {.2f, .7f, 0.f}},
        {mx::Type::Vector3, floats({.2f, .7f, .4f}), {.2f, .7f, .4f}},
        {mx::Type::Vector4, floats({.2f, .7f, .4f, .9f}), {.2f, .7f, .4f}},
        {mx::Type::Color3, floats({.8f, .3f, .1f}), {.8f, .3f, .1f}},
        {mx::Type::Color4, floats({.8f, .3f, .1f, .5f}), {.8f, .3f, .1f}},
    };
    boost::ut::test("node value preview") = [&f, values] {
        const Scratch scratch{f, "value-preview"};
        const auto material = MaterialCube(f);
        f.Do(AddMaterialGraph{material});
        const auto lit = PreviewImage(f, material);
        for (const auto &value : values) {
            const auto node = f.Append(material, "constant");
            f.Do(OpInputOf(node, "value", action::nodes::OpLiteral{value.Type, value.Words}));
            const std::array path{node};
            expect(HasPreviewValue(f.R, material, path));
            const auto image = PreviewImage(f, material, path);
            expect(MeanDifference(image, lit) > 8.f);
            const auto side = size_t(std::sqrt(image.size() / 4u));
            const auto *center = &image[(side / 2u * side + side / 2u) * 4u];
            for (size_t c = 0; c < 3u; ++c) {
                const float encoded = std::pow(value.Color[c], 1.f / 2.2f);
                // The viewport uses blue-first channel order.
                expect(std::abs(int(center[2u - c]) - int(std::lround(encoded * 255.f))) <= 1) << std::format("type {} channel {}: {} for {}", uint32_t(value.Type), c, int(center[2u - c]), std::lround(encoded * 255.f));
            }
        }
        const std::array surface{SurfaceNodeOf(f.R, material)};
        expect(!HasPreviewValue(f.R, material, surface));
        // Allow ray noise when comparing the restored lit preview with its original.
        expect(MeanDifference(PreviewImage(f, material), lit) < 2.f);
        f.Audit();
        f.ValidateReplay();
    };
}

// Check MaterialX examples and fixture materials for diagnostics, texture resolution and active lobes in raster and ray-traced views.
// Require identical documents and images after reimport.
void MaterialXDocuments(GraphFixture &f, GraphFixture &h) {
    const auto examples = std::filesystem::path{MESHEDITOR_SOURCE_DIR} / "lib/materialx/resources/Materials/Examples";
    const auto usd_fixtures = std::filesystem::path{MESHEDITOR_SOURCE_DIR} / "tests/fixtures/usd";
    std::vector<std::filesystem::path> documents{usd_fixtures / "materials.usda", usd_fixtures / "mtlx_reference.mtlx"};
    for (const auto *shader : {"StandardSurface", "OpenPbr", "GltfPbr", "UsdPreviewSurface"}) {
        for (const auto &entry : std::filesystem::directory_iterator{examples / shader})
            if (entry.path().extension() == ".mtlx") documents.push_back(entry.path());
    }
    std::ranges::sort(documents);
    for (const auto &path : documents) {
        boost::ut::test(std::format("materialx document {}", path.stem().string())) = [&f, &h, path] {
            const Scratch scratch{f, std::format("document-{}", path.stem().string())};
            MaterialCube(f, primitive::UVSphere{});
            const auto before = SortedEntities(f.R.view<const Material>());
            expect(LoadReporting(f, path).empty());
            expect(std::ranges::none_of(std::exchange(f.R.Resources.get<action::Errors>().Warnings, {}), [](const std::string &warning) { return warning.contains("missing texture"); }));
            auto materials = SortedEntities(f.R.view<const Material>());
            std::erase_if(materials, [&](state::Entity e) { return std::ranges::binary_search(before, e); });
            expect(!materials.empty());
            const Scratch document_scratch{h, std::format("document-{}-mtlx", path.stem().string())};
            MaterialCube(h, primitive::UVSphere{});
            LoadReporting(h, path);
            const auto viewport = FirstViewport(f.R);
            f.Do(action::UpdateOf<&ViewportDisplay::RayTracing, &RayTracingSettings::Diffuse>(viewport, DiffuseLighting::RayTraced));
            for (const auto material : materials) {
                if (path.filename() == "mtlx_reference.mtlx") {
                    const auto &record = f.R.Resources.get<const MaterialRecords>().GetSpan<PBRMaterial>()[MaterialIndexOf(f.R, material)];
                    expect(record.BaseColorTexture.Slot != InvalidSlot && (record.BaseColorTexture.Sampling & SamplingSrgb) != 0u);
                }
                AssignToMeshes(f, material);
                const auto image = f.Image();
                f.Do(action::UpdateOf<&ViewportDisplay::RayTracing, &RayTracingSettings::Enabled>(viewport, true));
                Draw(f, 1);
                f.Do(action::UpdateOf<&ViewportDisplay::RayTracing, &RayTracingSettings::Enabled>(viewport, false));
                if (LoadMaterialX(h, document_scratch.Dir.Path, f, material)) expect(h.Image() == image) << f.R.get<const Material>(material).Name;
            }
        };
    }
}

// Integrate OpenPBR lobes by quadrature and sampling across roughness and view cosine.
// Compare white and gray EON albedos, fuzz normalization, cosine moment and density, and F82-tint error at the tint angle.
constexpr std::string_view LobeKernel{R"(
inline uint LobeHash(uint x) {
    x ^= x >> 16; x *= 0x7feb352du; x ^= x >> 15; x *= 0x846ca68bu; x ^= x >> 16;
    return x;
}
kernel void LobeIntegrals(uint i [[thread_position_in_grid]], device const float2 *cases [[buffer(0)]], device float *out [[buffer(1)]]) {
    const float roughness = cases[i].x, mu = cases[i].y;
    const float3 v{sqrt(1.0f - mu * mu), 0.0f, mu};
    const float3 n(0,0,1);
    const auto eon = [&](float3 l, float color) {
        pbrlib::BSDF b;
        pbrlib::mx_oren_nayar_diffuse_bsdf({CLOSURE_TYPE_REFLECTION, l, v, n, {}, 1.f}, 1, color, roughness, n, true, b);
        return b.response.x;
    };
    // Concentrate quadrature near both grazing fuzz and normal-incidence refraction peaks.
    constexpr uint Polar = 2048u, Azimuth = 512u;
    float white = 0.0f, gray = 0.0f, fuzz = 0.0f, fuzz_cosine = 0.0f;
    // Rejected proposals (including total internal reflection) contribute zero in both integrals.
    const float a = .22f + .55f * roughness;
    const eevee_microfacet::VisibleGgx reflection{v, float2(.5f * a, a), 0};
    const eevee_microfacet::VisibleGgx transmission{v, float2(a, .8f * a), mu < .5f ? .72f : 1.55f};
    float3 integrated(0), sampled(0);
    for (uint t = 0u; t < Polar; ++t) {
        const float x = (float(t) + 0.5f) / float(Polar), c = x * x * (3.f - 2.f * x), s = sqrt(1.0f - c * c);
        const float dw = 6.f * x * (1.f - x) / float(Polar) * 2.0f * M_PI_F / float(Azimuth);
        for (uint p = 0u; p < Azimuth; ++p) {
            const float phi = 2.0f * M_PI_F * (float(p) + 0.5f) / float(Azimuth);
            const float3 l{s * cos(phi), s * sin(phi), c};
            white += eon(l, 1.f) * dw;
            gray += eon(l, .5f) * dw;
            const float d = pbrlib::mx_zeltner_sheen_brdf(l, v, n, mu, max(roughness, .01f));
            fuzz += d * dw;
            fuzz_cosine += d * c * dw;
            integrated += dw * float3(eevee_microfacet::ReflectionPdf(n, l, v, a), reflection.Evaluate(l).pdf, transmission.Evaluate(-l).pdf);
        }
    }
    constexpr uint Samples = 1u << 18;
    float gray_sampled = 0.0f, fuzz_sampled = 0.0f, mismatch = 0.0f;
    for (uint k = 0u; k < Samples; ++k) {
        const uint h = LobeHash(i * Samples + k);
        const float2 u{(float(k) + 0.5f) / float(Samples), float(h >> 8) / 16777216.0f};
        const float radius = sqrt(u.x), phi = 2.0f * M_PI_F * u.y;
        const float3 l{radius * cos(phi), radius * sin(phi), sqrt(max(0.0f, 1.0f - u.x))};
        gray_sampled += eon(l, .5f) / (max(l.z, 1e-7f) / M_PI_F);
        float pdf;
        const float3 w = pbrlib::mx_zeltner_sheen_importance_sample(float2(u.y, 1.f - u.x), v, n, roughness, pdf);
        fuzz_sampled += w.z;
        sampled += float3(eevee_microfacet::SampleReflection(u, v, a).pdf > 0.f, reflection.Direction(u).z > 0.f, transmission.Direction(u).z < 0.f);
        const float d = pbrlib::mx_zeltner_sheen_brdf(w, v, n, mu, max(roughness, .01f));
        if (d > 1e-4f) mismatch = max(mismatch, abs(pdf - d) / d);
    }
    const float3 f0(0.5f, 0.2f, 0.9f), tint(0.3f, 1.0f, 0.6f);
    const float3 tinted = pbrlib::mx_fresnel_hoffman_schlick(1.f / 7.f, pbrlib::mx_init_fresnel_schlick(f0, tint, 1, 5, 0, 1)), schlick = pbrlib::mx_fresnel_schlick(1.f / 7.f, f0, float3(1)) * tint;
    device float *o = out + i * 13u;
    const float3 delta = abs(integrated - sampled / float(Samples));
    o[10] = delta.x; o[11] = delta.y; o[12] = delta.z;
    o[0] = white; o[1] = pbrlib::mx_oren_nayar_compensated_diffuse_dir_albedo(mu, roughness, 1.f).x; o[2] = gray; o[3] = pbrlib::mx_oren_nayar_compensated_diffuse_dir_albedo(mu, roughness, .5f).x;
    o[4] = fuzz; o[5] = fuzz_cosine; o[6] = gray_sampled / float(Samples); o[7] = fuzz_sampled / float(Samples);
    o[8] = mismatch; o[9] = max3(abs(tinted.x - schlick.x), abs(tinted.y - schlick.y), abs(tinted.z - schlick.z)) / max3(schlick.x, schlick.y, schlick.z);
}
)"};

// Require unit white EON albedo and fuzz integral, convergence to the reference integrals and agreement with tinted Schlick at the tint angle.
void OpenPbrLobes(GraphFixture &f) {
    boost::ut::test("openpbr lobe furnace and sampling") = [&f] {
        const auto &ctx = f.R.Resources.get<const mtl::Context>();
        std::vector<std::array<float, 2>> cases;
        for (const float roughness : {0.f, .1f, .3f, .5f, .7f, 1.f}) {
            for (const float mu : {.05f, .2f, .4f, .6f, .8f, 1.f}) cases.push_back({roughness, mu});
        }
        const mtl::AutoreleaseScope pool;
        const auto text = msl::Load(Paths::Shaders(), "EeveeMicrofacet.h").Text + std::string{LobeKernel};
        NS::Error *error = nullptr;
        const auto options = NS::TransferPtr(MTL::CompileOptions::alloc()->init());
        options->setMathMode(MTL::MathModeSafe);
        const auto library = NS::TransferPtr(ctx.Device->newLibrary(mtl::Str(text).get(), options.get(), &error));
        expect(library.get() != nullptr);
        if (!library) return;
        const auto function = NS::TransferPtr(MTL4::LibraryFunctionDescriptor::alloc()->init());
        function->setName(mtl::Str("LobeIntegrals").get());
        function->setLibrary(library.get());
        const auto descriptor = NS::TransferPtr(MTL4::ComputePipelineDescriptor::alloc()->init());
        descriptor->setComputeFunctionDescriptor(function.get());
        const auto pipeline = NS::TransferPtr(f.R.Resources.get<const mtl::LibraryCache>().PipelineCompiler()->newComputePipelineState(descriptor.get(), nullptr, &error));
        expect(pipeline.get() != nullptr);
        if (!pipeline) return;
        const mtl::ResidentBuffer inputs{ctx, cases.size() * sizeof(cases[0])}, outputs{ctx, cases.size() * 13u * sizeof(float)};
        std::memcpy(inputs.Contents().data(), cases.data(), cases.size() * sizeof(cases[0]));
        auto command = ctx.Begin();
        {
            mtl::PassChain passes{command};
            const auto encoder = passes.BeginCompute("Lobes");
            encoder->setComputePipelineState(pipeline.get());
            command.SetAddress(inputs.Address(), 0u);
            command.SetAddress(outputs.Address(), 1u);
            encoder->dispatchThreads(MTL::Size{cases.size(), 1u, 1u}, MTL::Size{std::min<size_t>(cases.size(), 32u), 1u, 1u});
        }
        expect(ctx.Run(std::move(command)).Error.empty());
        const auto *out = reinterpret_cast<const float *>(outputs.Contents().data());
        for (size_t i = 0; i < cases.size(); ++i) {
            const auto *o = out + i * 13u;
            const auto at = std::format("roughness {} cosine {}", cases[i][0], cases[i][1]);
            expect(std::abs(o[0] - 1.f) < 5e-3f && std::abs(o[1] - 1.f) < 1e-5f) << at;
            expect(std::abs(o[2] - o[3]) < 5e-3f) << at;
            expect(std::abs(o[4] - 1.f) < 1e-2f) << at;
            expect(std::abs(o[6] - o[3]) < 1e-2f) << at;
            expect(std::abs(o[7] - o[5]) < 1e-2f) << at;
            expect(o[8] < 1e-3f) << at;
            expect(o[9] < 1e-5f) << at;
            expect(std::max({o[10], o[11], o[12]}) < .01f) << at << o[10] << o[11] << o[12];
        }
    };
}

void TestMaterialGraphs() {
    if (!Render) return;
    GraphFixture f, g, h;
    // Reload the same view and compare every sampled frame with the live material.
    const auto roundtrip = [&](const std::filesystem::path &path, std::initializer_list<double> frames = {1}, uint32_t preview_size = 0, int tolerance = 0) {
        f.Do(action::io::SaveUsd{.Path = path, .PreviewSize = preview_size});
        g.Begin(path.string() + ".project");
        expect(LoadReporting(g, path).empty());
        MaterialView(g);
        for (const double frame : frames) {
            for (auto *scene : {&f, &g}) scene->Do(action::timeline::SetFrame{frame});
            const auto saved = f.Image(), loaded = g.Image();
            expect(saved.size() == loaded.size() && Difference(saved, loaded) <= tolerance) << path.filename().string() << frame << Difference(saved, loaded);
        }
    };
    // An edit of the name in the graph or a subgraph and its undo and redo recompile the program.
    boost::ut::test("material coordinate name") = [&] {
        const Scratch scratch{f, "coordinate-name"};
        const auto m = MaterialCube(f);
        f.Do(AddMaterialGraph{m});
        const auto reads = [&](std::string_view name) {
            const auto &attributes = f.R.get<const MaterialProgram>(m).Attributes;
            return attributes.size() == 1u && attributes[0].Name == name;
        };
        const auto follows = [&](auto &&edit) {
            expect(reads("st"));
            edit();
            expect(reads("st1"));
            f.Undo();
            expect(reads("st"));
            f.Redo();
            expect(reads("st1"));
            f.Undo();
        };
        const auto coordinates = f.Append(m, "texcoord");
        LinkInput(f, m, f.Append(m, "separate2", {From("in", coordinates)}), PbrInput::Roughness);
        const auto rename = [&] { Text("geomprop", "st1")(f, coordinates); };
        follows(rename);
        f.Do(action::nodes::Collapse{m, {coordinates}});
        follows(rename);
    };
    // An imported index selects a UV map by name and exports as the same index.
    boost::ut::test("materialx coordinate index") = [&] {
        const Scratch scratch{f, "imported-index"}, reload{h, "imported-index-reload"};
        MaterialCube(f);
        MaterialCube(h);
        const auto document = [](std::string_view index) {
            return std::format(R"(<materialx version="1.39">
              <constant name="one" type="integer"><input name="value" type="integer" value="1"/></constant>
              <dot name="pass" type="integer"><input name="in" type="integer" nodename="one"/></dot>
              <add name="sum" type="integer"><input name="in1" type="integer" nodename="one"/><input name="in2" type="integer" value="1"/></add>
              <texcoord name="uv" type="vector2"><input name="index" type="integer" nodename="{}"/></texcoord>
              <texcoord name="wide" type="vector3"><input name="index" type="integer" value="2"/></texcoord>
              <separate2 name="xy" type="multioutput"><input name="in" type="vector2" nodename="uv"/></separate2>
              <convert name="paint" type="color3"><input name="in" type="vector3" nodename="wide"/></convert>
              <gltf_pbr name="s" type="surfaceshader"><input name="base_color" type="color3" nodename="paint"/><input name="roughness" type="float" nodename="xy" output="outx"/></gltf_pbr>
              <surfacematerial name="m" type="material"><input name="surfaceshader" type="surfaceshader" nodename="s"/></surfacematerial>
            </materialx>)",
                               index);
        };
        const auto names = [](const Fixture &scene, state::Entity material) {
            return scene.R.get<const MaterialProgram>(material).Attributes | std::views::transform(&ops::Attribute::Name) | std::ranges::to<std::set<std::string>>();
        };
        const std::set<std::string> read{"st1", "st2"};
        LoadText(f, scratch.Dir.Path / "index.mtlx", document("pass"));
        const auto material = NewestMaterial(f);
        expect(names(f, material) == read);
        const auto text = WriteMaterialX(f.R, material);
        expect(text && text->contains("<texcoord") && !text->contains("<geompropvalue"));
        if (const auto again = LoadMaterialX(h, reload.Dir.Path, f, material)) expect(names(h, *again) == read);
        const auto computed = scratch.Dir.Path / "computed.mtlx";
        const auto sum = document("sum");
        expect(File::WriteAtomic(computed, std::as_bytes(std::span{sum})).has_value());
        const auto errors = LoadReporting(f, computed);
        expect(errors.size() == 1u && errors[0].contains("computes or animates its texture coordinate index")) << errors.size();
    };
    boost::ut::test("material animated graph") = [&] {
        const Scratch scratch{f, "animated"};
        const auto m = MaterialCube(f);
        f.Do(AddMaterialGraph{m});
        const auto value = Constant(f, m, {0.f, 0.f, 1.f});
        LinkInput(f, m, f.Append(m, "multiply", {From("in1", value), From("in2", value)}), PbrInput::BaseColor);
        const auto key = [&] { f.Do(action::animation::InsertKey{{value, InputTarget(f.OpSocket(value, "value"), mx::Type::Color3)}}); };
        key();
        const auto blue = f.Image();
        f.Do(action::timeline::SetFrame{25});
        SetConstant(f, value, "value", {1.f, 0.f, 0.f});
        key();
        f.Do(action::timeline::SetFrame{13});
        const auto middle = f.Image();
        expect(middle != blue);
        f.Do(action::nodes::Collapse{m, {value}});
        const auto subgraph = GraphOf(f.R, value);
        f.Do(action::nodes::ExposeSocket{subgraph, value, f.OpSocket(value, "value"), "Tint"});
        f.Do(action::timeline::SetFrame{1});
        expect(f.Image() == blue);
        roundtrip(scratch.Dir.Path / "animated.usda", {1, 25, 13});
        expect(g.Image() == middle);
        const auto &bindings = g.R.get<const MaterialProgram>(NewestMaterial(g)).Bindings;
        expect(std::ranges::count_if(bindings, [&](const auto &b) { return b.Channel(g.R) != nullptr; }) == 1);
    };
    Equivalences(f);
    MaterialPreviews(f);
    ValuePreviews(f);
    ExportRoundTrips(f, g, h);
    OpImages(f, h);
    const auto exported = [&](Fixture &from, const std::filesystem::path &path) {
        action::io::Apply(from.R, action::io::SaveGltf{path, 256u});
        const Scratch scratch{g, "exported"};
        MaterialView(g);
        g.Do(action::io::LoadGltf{path});
        return Difference(g.Image(), from.Image());
    };
    // An op writes its image as linear OpenEXR.
    boost::ut::test("material op image exports") = [&] {
        for (const float size : {.1f, .02f}) {
            const Scratch scratch{f, "op-image-exports"};
            const auto m = MaterialCube(f);
            f.Do(AddMaterialGraph{m});
            const auto blur = f.Append(m, "blur", {Literal("size", size)});
            f.Do(OpInputOf(blur, "in", ImageRead{AddImage(f, Textures / "NormalTangentTest_BaseColor.png"), true}));
            ShowImage(f, m, blur, f.Out(blur));
            expect(exported(f, scratch.Dir.Path / "baked.gltf") <= 4) << size;
            // The live image holds 32-bit floats, and a loaded one 16-bit floats.
            roundtrip(scratch.Dir.Path / "blurred.usda", {1}, 0u, 1);
            const Scratch read{h, "op-image-exports-read"};
            ReadExported(f, m, h, scratch.Dir.Path / "blurred.mtlx");
            expect(exported(h, read.Dir.Path / "stored.gltf") <= 4) << size;
        }
    };
    // A glTF slot fixes the encoding of its texture.
    boost::ut::test("material texture encodings") = [&] {
        struct Case {
            const char *File;
            uint16_t Texture;
            uint16_t Sampling;
        };
        for (const auto &[file, texture, sampling] : {
                 Case{"NormalTangentTest_BaseColor.png", Offset(&PBRMaterial::BaseColorTexture), DefaultSampling},
                 {"NormalTangentTest_BaseColor.png", Offset(&PBRMaterial::EmissiveTexture), DefaultSampling},
                 {"NormalTangentTest_Normal.png", Offset(&PBRMaterial::NormalTexture), DefaultColorSampling},
                 {"NormalTangentTest_BaseColor.png", uint16_t(Offset(&PBRMaterial::RoughnessTexture) + offsetof(TextureChannel, Texture)), DefaultColorSampling},
             }) {
            const Scratch scratch{f, "encodings"};
            const auto m = MaterialCube(f);
            SetField(f, m, Offset(&PBRMaterial::EmissiveFactor), vec3{.5f, .5f, .5f});
            const auto slot = ImageSlot(f, Textures / file);
            SetField(f, m, uint16_t(texture + offsetof(TextureInfo, Slot)), slot);
            const auto encoded = f.Image();
            SetField(f, m, uint16_t(texture + offsetof(TextureInfo, Sampling)), sampling);
            expect(f.Image() != encoded) << file << texture;
            expect(exported(f, scratch.Dir.Path / "encoded.gltf") <= 2) << file << texture;
        }
        // Two slots read one image with opposite encodings, both unlike the slot's own.
        const Scratch scratch{f, "shared-encodings"};
        const auto m = MaterialCube(f);
        const auto slot = ImageSlot(f, Textures / "NormalTangentTest_BaseColor.png");
        SetField(f, m, Offset(&PBRMaterial::EmissiveFactor), vec3{.5f, .5f, .5f});
        for (const auto &[texture, sampling] : {std::pair{Offset(&PBRMaterial::EmissiveTexture), DefaultSampling}, {Offset(&PBRMaterial::NormalTexture), DefaultColorSampling}}) {
            SetField(f, m, uint16_t(texture + offsetof(TextureInfo, Slot)), slot);
            SetField(f, m, uint16_t(texture + offsetof(TextureInfo, Sampling)), sampling);
        }
        expect(exported(f, scratch.Dir.Path / "encoded.gltf") <= 4);
    };
    // A mapped normal turns past the view of each face in small steps.
    boost::ut::test("material normals facing away") = [&f] {
        const Scratch scratch{f, "normals-away"};
        const auto m = MaterialCube(f);
        f.Do(AddMaterialGraph{m});
        const auto normal = f.Append(m, "constant");
        const auto turn = [&](float degrees) {
            const float angle = degrees * std::numbers::pi_v<float> / 180.f;
            f.Do(OpInputOf(normal, "value", action::nodes::OpLiteral{mx::Type::Vector3, {std::bit_cast<uint32_t>(std::sin(angle)), 0u, std::bit_cast<uint32_t>(std::cos(angle))}}));
        };
        turn(20.f);
        LinkInput(f, m, normal, PbrInput::Normal);
        auto last = f.Image();
        for (float degrees = 21.f; degrees < 88.f; degrees += 1.f) {
            turn(degrees);
            auto image = f.Image();
            expect(Difference(image, last) <= 12) << degrees << Difference(image, last);
            last = std::move(image);
        }
    };
    // A mirror direction inside the surface leaves a ray nothing to hit, which drew a glossy lobe nearly black.
    boost::ut::test("ray traced normals facing away") = [&f] {
        const Scratch scratch{f, "ray-normals-away"};
        const auto expect_lit = [&](std::string_view lobe) {
            const auto center = [&](const std::vector<std::byte> &image) {
                const size_t size = size_t(std::sqrt(image.size() / 4u));
                float sum = 0.f;
                for (size_t y = size * 3u / 8u; y < size * 5u / 8u; ++y)
                    for (size_t x = size * 3u / 8u; x < size * 5u / 8u; ++x) sum += float(image[(y * size + x) * 4u + 1u]);
                return sum / float(size * size / 16u);
            };
            const float raster = center(f.Image());
            f.Do(action::UpdateOf<&ViewportDisplay::RayTracing, &RayTracingSettings::Enabled>(FirstViewport(f.R), true));
            const float ray = center(RayImage(f));
            f.Do(action::UpdateOf<&ViewportDisplay::RayTracing, &RayTracingSettings::Enabled>(FirstViewport(f.R), false));
            expect(raster > 20.f && ray > .75f * raster) << lobe << raster << ray;
        };
        const primitive::Cube cube{.HalfExtents = vec3(3)};
        const auto turned = [&](state::Entity m, PbrInput input) {
            const float angle = 80.f * std::numbers::pi_v<float> / 180.f;
            f.Do(AddMaterialGraph{m});
            LinkInput(f, m, Constant(f, m, {std::sin(angle), 0.f, std::cos(angle)}), input);
        };
        const auto metal = MaterialCube(f, cube);
        SetField(f, metal, Offset(&PBRMaterial::MetallicFactor), 1.f);
        SetField(f, metal, Offset(&PBRMaterial::RoughnessFactor), .3f);
        turned(metal, PbrInput::Normal);
        expect_lit("base");
        // Only the coat reflects.
        const auto coated = MaterialCube(f, cube);
        SetField(f, coated, Offset(&PBRMaterial::BaseColorFactor), vec4{0, 0, 0, 1});
        SetField(f, coated, uint16_t(Offset(&PBRMaterial::Specular) + offsetof(Specular, Factor)), 0.f);
        SetField(f, coated, uint16_t(Offset(&PBRMaterial::Clearcoat) + offsetof(Clearcoat, Factor)), 1.f);
        SetField(f, coated, uint16_t(Offset(&PBRMaterial::Clearcoat) + offsetof(Clearcoat, RoughnessFactor)), .1f);
        turned(coated, PbrInput::ClearcoatNormal);
        expect_lit("coat");
        MaterialCube(f, cube);
        LoadText(f, scratch.Dir.Path / "metal.mtlx", R"(<materialx version="1.39">
          <normalmap name="turned" type="vector3"><input name="in" type="vector3" value="0.9924,0.5,0.5868"/></normalmap>
          <conductor_bsdf name="metal" type="BSDF"><input name="roughness" type="vector2" value="0.01,0.01"/><input name="normal" type="vector3" nodename="turned"/></conductor_bsdf>
          <surface name="s" type="surfaceshader"><input name="bsdf" type="BSDF" nodename="metal"/></surface>
          <surfacematerial name="m" type="material"><input name="surfaceshader" type="surfaceshader" nodename="s"/></surfacematerial>
        </materialx>)");
        AssignToMeshes(f, NewestMaterial(f));
        expect_lit("MaterialX lobe");
    };
    boost::ut::test("material graph subgraphs") = [&f] {
        using namespace action::nodes;
        const Scratch scratch{f, "subgraphs"};
        const auto m = MaterialCube(f);
        const auto mesh = f.R.get<const ObjectGeometry>(FindActiveEntity(f.R)).Entity;
        const auto plain = f.Image();
        f.Do(AddMaterialGraph{m});
        const auto added = [&](state::Entity graph) {
            f.Do(AddNode{graph, KindNode{KindOf<SubgraphNode>}});
            return UserSubgraph(f.R.get<const SubgraphNode>(ActiveNodeOf(f.R, graph)).SubgraphId);
        };
        const auto shape = added(mesh);
        f.Do(AddNode{shape, KindNode{KindOf<Join>}});
        const auto ops = added(m), inner = added(ops);
        f.CheckEnd();
        for (const auto graph : {m, ops, inner}) {
            f.Fails(AddNode{graph, KindNode{KindOf<Join>}});
            f.Fails(AddNode{graph, UserSubgraphNode{shape}});
            f.Fails(AddNode{graph, BuiltinSubgraphNode{BuiltinSubgraphId::LoopCut}});
        }
        const auto color = Constant(f, inner, {.1f, .8f, .2f});
        f.Do(ExposeSocket{inner, color, f.Out(color), {}});
        const auto inner_use = NodesOf(f.R, ops).front();
        f.Do(ExposeSocket{ops, inner_use, InterfaceOf(f.R, inner_use)->Ports.front().Id, {}});
        f.Fails(DeleteItems{{inner_use}});
        f.Do(AddNode{m, UserSubgraphNode{ops}});
        const auto use = ActiveNodeOf(f.R, m);
        f.Do(action::nodes::Link{m, use, InterfaceOf(f.R, use)->Ports.front().Id, SurfaceNodeOf(f.R, m), uint16_t(PbrInput::BaseColor)});
        expect(f.Image() != plain && !f.Fault(use));
        f.CheckEnd();
        // The same subgraph works in a geometry graph.
        f.Do(AddNode{mesh, UserSubgraphNode{ops}});
        f.CheckEnd();
    };
    MaterialXDocuments(f, h);
    boost::ut::test("material UDIM and USD preview tiles") = [&] {
        const Scratch scratch{f, "tiles"};
        const auto usd = std::filesystem::path{MESHEDITOR_SOURCE_DIR} / "tests/fixtures/usd";
        expect(LoadReporting(f, usd / "ray_features.usda").empty());
        const auto tiles = [](Fixture &scene) {
            const auto sets = scene.R.view<const Udim>();
            expect(boost::ut::fatal(sets.size() == 1u));
            const auto id = *sets.begin();
            expect(scene.R.get<const Udim>(id).Tiles.size() == 2u);
            return id;
        };
        const auto id = tiles(f);
        MaterialView(f);
        const auto original = f.Image();
        f.Do(action::object::SetUdim{usd / "computed_opacity/opacity.1002.png", id, 1001});
        const auto changed = f.Image();
        expect(changed != original);
        f.Undo();
        expect(f.Image() == original);
        f.Redo();
        expect(f.Image() == changed);
        for (const auto *name : {"tiles.usda", "tiles.usdz"}) {
            roundtrip(scratch.Dir.Path / name);
            tiles(g);
        }
        const auto mtlx = scratch.Dir.Path / "tile.mtlx";
        for (const auto [material, m] : g.R.view<const Material>().each())
            if (m.Name == "Masked") g.Do(action::io::SaveMaterialX{material, mtlx});
        const Scratch document{h, "tiles-materialx"};
        expect(LoadReporting(h, mtlx).empty());
        tiles(h);
        f.Do(action::object::SetUdim{usd / "computed_opacity/opacity.1001.png", id});
        expect(f.Image() == original);

        const auto material = ActiveMaterial(f);
        SetField(f, material, Offset(&PBRMaterial::Model), SurfaceModel::UsdPreview);
        for (const auto [object, geometry] : f.R.view<const ObjectGeometry>().each()) {
            const auto &name = f.R.get<const Name>(object).Value;
            if (name == "Masked" || name == "Blended") f.Do(action::object::SetMaterialAssignment{0u, material, geometry.Entity});
        }
        f.Do(AddMaterialGraph{material});
        LinkInput(f, material, PositionColor(f, material), PbrInput::BaseColor);
        LinkInput(f, material, f.Append(material, "separate2", {From("in", f.Append(material, "texcoord"))}), PbrInput::Roughness);
        const auto path = scratch.Dir.Path / "preview.usda";
        const auto baked = [&] { return std::ranges::any_of(std::filesystem::directory_iterator{scratch.Dir.Path}, [](const auto &file) { return file.path().extension() == ".exr"; }); };
        f.Do(action::io::SaveUsd{.Path = path});
        expect(!baked());
        roundtrip(path, {1}, 32);
        expect(baked() && g.R.view<const Material>().size() == f.R.view<const Material>().size());
    };
    boost::ut::test("material USD preview opacity") = [&] {
        const Scratch scratch{f, "preview-opacity"};
        const auto m = MaterialCube(f);
        SetField(f, m, Offset(&PBRMaterial::Model), SurfaceModel::UsdPreview);
        SetField(f, m, Offset(&PBRMaterial::AlphaCutoff), 0.f);
        SetField(f, m, Offset(&PBRMaterial::BaseColorFactor), vec4{.5f, .4f, .2f, 0.f});
        SetField(f, m, Offset(&PBRMaterial::EmissiveFactor), vec3{1, 0, 0});
        SetField(f, m, Offset(&PBRMaterial::Displacement), .25f);
        const auto visible = f.Image();
        SetField(f, m, Offset(&PBRMaterial::Presence), 1u);
        const auto hidden = f.Image();
        expect(visible != hidden);
        SetField(f, m, Offset(&PBRMaterial::AlphaCutoff), .25f);
        expect(f.Image() == hidden);
        f.Undo();
        f.Undo();
        expect(f.Image() == visible);
        roundtrip(scratch.Dir.Path / "preview.usda");
        SetField(f, m, Offset(&PBRMaterial::AlphaCutoff), .25f);
        const auto ray_image = [&] {
            f.Do(action::UpdateOf<&ViewportDisplay::RayTracing, &RayTracingSettings::Enabled>(FirstViewport(f.R), true));
            auto image = RayImage(f);
            f.Do(action::UpdateOf<&ViewportDisplay::RayTracing, &RayTracingSettings::Enabled>(FirstViewport(f.R), false));
            return image;
        };
        const auto ray_hidden = ray_image();
        f.Do(AddMaterialGraph{m});
        const auto coverage = Constant(f, m, {1.f});
        LinkInput(f, m, coverage, PbrInput::Alpha);
        expect(f.Image() != hidden);
        SetConstant(f, coverage, "value", {.1f});
        expect(f.Image() == hidden);
        LinkInput(f, m, f.Append(m, "multiply", {From("in1", coverage), Literal("in2", .5f)}), PbrInput::Alpha);
        expect(f.Image() == hidden);
        expect(ray_image() == ray_hidden);
        SetField(f, m, Offset(&PBRMaterial::Model), SurfaceModel::OpenPbr);
        expect(f.Image() != hidden);
        SetConstant(f, coverage, "value", {0.f});
        expect(f.Image() == hidden);
        expect(std::ranges::any_of(g.R.Resources.get<const MaterialRecords>().GetSpan<PBRMaterial>(), [](const auto &r) { return r.Model == SurfaceModel::UsdPreview && r.Displacement == .25f; }));
    };
    boost::ut::test("materialx shared glass boundary") = [&] {
        const Scratch scratch{f, "boundary"};
        MaterialCube(f, primitive::Cube{.HalfExtents = vec3(20)});
        LoadText(f, scratch.Dir.Path / "glass.mtlx", R"(<materialx version="1.39">
          <dielectric_bsdf name="glass" type="BSDF"><input name="scatter_mode" type="string" value="RT"/></dielectric_bsdf>
          <anisotropic_vdf name="red" type="VDF"><input name="absorption" type="vector3" value="0,1,1"/></anisotropic_vdf>
          <anisotropic_vdf name="blue" type="VDF"><input name="absorption" type="vector3" value="1,1,0"/></anisotropic_vdf>
          <layer name="a" type="BSDF"><input name="top" type="BSDF" nodename="glass"/><input name="base" type="VDF" nodename="red"/></layer>
          <layer name="b" type="BSDF"><input name="top" type="BSDF" nodename="glass"/><input name="base" type="VDF" nodename="blue"/></layer>
          <mix name="tint" type="BSDF"><input name="fg" type="BSDF" nodename="a"/><input name="bg" type="BSDF" nodename="b"/><input name="mix" type="float" value="0"/></mix>
          <uniform_edf name="light" type="EDF"><input name="color" type="color3" value="0.01,0,0"/></uniform_edf>
          <multiply name="glow" type="EDF"><input name="in1" type="EDF" nodename="light"/><input name="in2" type="float" value="0.5"/></multiply>
          <surface name="s" type="surfaceshader"><input name="bsdf" type="BSDF" nodename="tint"/><input name="edf" type="EDF" nodename="glow"/></surface>
          <surfacematerial name="Glass" type="material"><input name="surfaceshader" type="surfaceshader" nodename="s"/></surfacematerial>
        </materialx>)");
        const auto material = NewestMaterial(f);
        AssignToMeshes(f, material);
        MaterialCube(f);
        MirrorFloor(f);
        const auto blue = RayImage(f);
        for (const auto [node, op] : f.R.view<const Op>().each())
            if (op.Node == "mix") SetConstant(f, node, "mix", {1});
        const auto red = RayImage(f);
        expect(Difference(red, blue) > 64);
    };
    boost::ut::test("materialx distribution graph") = [&] {
        const Scratch scratch{f, "distribution"}, reload{h, "distribution-reload"};
        MaterialCube(f);
        MaterialCube(h);
        LoadText(f, scratch.Dir.Path / "layer.mtlx", R"(<materialx version="1.39">
            <oren_nayar_diffuse_bsdf name="red" type="BSDF"><input name="color" type="color3" value="1,0,0"/></oren_nayar_diffuse_bsdf>
            <LamaDiffuse name="green" type="BSDF"><input name="color" type="color3" value="0,1,0"/><input name="roughness" type="float" value="0.7"/></LamaDiffuse>
            <time name="clock" type="float"/>
            <mix name="paint" type="BSDF"><input name="fg" type="BSDF" nodename="red"/><input name="bg" type="BSDF" nodename="green"/><input name="mix" type="float" nodename="clock"/></mix>
            <dielectric_bsdf name="glaze" type="BSDF"><input name="retroreflective" type="boolean" value="true"/></dielectric_bsdf>
            <flake3d name="flakes" type="multioutput"/>
            <translucent_bsdf name="back" type="BSDF"><input name="weight" type="float" nodename="flakes" output="rand"/></translucent_bsdf>
            <layer name="base" type="BSDF"><input name="top" type="BSDF" nodename="back"/><input name="base" type="BSDF" nodename="paint"/></layer>
            <layer name="finish" type="BSDF"><input name="top" type="BSDF" nodename="glaze"/><input name="base" type="BSDF" nodename="base"/></layer>
            <uniform_edf name="light" type="EDF"><input name="color" type="color3" value="0,0,0.1"/></uniform_edf>
            <generalized_schlick_edf name="glow" type="EDF"><input name="base" type="EDF" nodename="light"/><input name="color90" type="color3" value="0,0,0"/></generalized_schlick_edf>
            <conductor_bsdf name="metal" type="BSDF"/>
            <generalized_schlick_bsdf name="film" type="BSDF"><input name="thinfilm_thickness" type="float" value="350"/></generalized_schlick_bsdf>
            <layer name="coated" type="BSDF"><input name="top" type="BSDF" nodename="film"/><input name="base" type="BSDF" nodename="metal"/></layer>
            <sheen_bsdf name="fabric" type="BSDF"><input name="mode" type="string" value="zeltner"/></sheen_bsdf>
            <layer name="cloth" type="BSDF"><input name="top" type="BSDF" nodename="fabric"/><input name="base" type="BSDF" nodename="coated"/></layer>
            <mix name="all" type="BSDF"><input name="fg" type="BSDF" nodename="finish"/><input name="bg" type="BSDF" nodename="cloth"/><input name="mix" type="float" value="0.75"/></mix>
            <surface name="s" type="surfaceshader"><input name="bsdf" type="BSDF" nodename="all"/><input name="edf" type="EDF" nodename="glow"/></surface>
            <surfacematerial name="m" type="material"><input name="surfaceshader" type="surfaceshader" nodename="s"/></surfacematerial>
        </materialx>)");
        const auto material = NewestMaterial(f);
        AssignToMeshes(f, material);
        const auto image = f.Image();
        if (LoadMaterialX(h, reload.Dir.Path, f, material)) expect(h.Image() == image);
        f.Do(action::timeline::SetFrame{12});
        const auto mixed = f.Image();
        expect(mixed != image);
        for (const auto [node, op] : f.R.view<const Op>().each())
            if (op.Node == "uniform_edf") {
                SetConstant(f, node, "color", {1, 0, 0});
                break;
            }
        expect(f.Image() != mixed);
        f.Undo();
        expect(f.Image() == mixed);
        roundtrip(scratch.Dir.Path / "layer.usda", {1, 12});
    };
    OpenPbrLobes(f);
}
