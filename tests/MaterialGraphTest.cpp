#include "File.h"
#include "GraphFixture.h"
#include "action/Io.h"
#include "gltf/SourceAssets.h"
#include "gpu/PbrFeature.h"
#include "graph/MaterialGraphs.h"
#include "materialx/Library.h"
#include "metal/AutoreleaseScope.h"
#include "metal/MetalCpp.h"
#include "metal/MslSource.h"
#include "metal/PassChain.h"
#include "render/GpuBuffers.h"
#include "render/MaterialComponents.h"
#include "viewport/FrameState.h"
#include "viewport/MaterialPreview.h"
#include "viewport/ViewportDisplay.h"

using boost::ut::expect;

namespace {
using namespace graph;
using action::nodes::AddMaterialGraph, action::nodes::Link;

const auto Textures = std::filesystem::path{MESHEDITOR_SOURCE_DIR} / "external/glTF-Sample-Assets/Models/NormalTangentTest/glTF";

// A scratch folder of the name, in which the fixture begins a project.
struct Scratch {
    TestDir Dir;
    Scratch(GraphFixture &f, std::string_view name) : Dir{std::format("/tmp/mesheditor-scratch/material-{}", name).c_str()} { f.Begin(Dir.Path); }
};

// The material whose record was added last.
state::Entity NewestMaterial(const Fixture &f) {
    const auto materials = SortedEntities(f.R.view<const Material>());
    return *std::ranges::max_element(materials, {}, [&](state::Entity e) { return f.R.get<const Material>(e).Index; });
}
// Shades the view's materials without overlays, with anisotropic filtering off so a program's texture lookups filter as the material's do.
void MaterialView(Fixture &f) {
    f.Do(action::view::SetViewportShading{FirstViewport(f.R), ViewportShadingMode::MaterialPreview});
    f.Do(action::UpdateOf<&ViewportDisplay::ShowOverlays>(FirstViewport(f.R), false));
    f.Do(action::UpdateOf<&AnisotropicFilter::Value>(state::Document, AnisotropicFilterLevel::Off));
}
// Shades the view's materials, and adds a material that the active mesh's first primitive draws.
state::Entity ActiveMaterial(Fixture &f) {
    MaterialView(f);
    f.Do(action::object::AddMaterial{0u});
    return NewestMaterial(f);
}
// A shaded cube, or another shape at the position, whose first primitive draws a new material.
state::Entity MaterialCube(Fixture &f, PrimitiveParameters shape = primitive::Cube{}, vec3 position = {}) {
    f.Add(action::object::AddMeshPrimitive{std::move(shape), std::make_unique<MeshObjectCreateInfo>(MeshObjectCreateInfo{.Transform = {.P = position}})});
    return ActiveMaterial(f);
}
template<typename T> void SetField(Fixture &f, state::Entity material, uint16_t offset, T value) { f.Do(action::object::UpdateMaterial<T>{material, offset, value}); }
// Sets the material field to the value, a float or a color.
void SetValue(Fixture &f, state::Entity material, uint16_t offset, const std::vector<float> &value) {
    if (value.size() == 1u) SetField(f, material, offset, value[0]);
    else SetField(f, material, offset, vec3{value[0], value[1], value[2]});
}
// Sets the op's input of the name to the value, a float or a color.
void SetConstant(GraphFixture &f, state::Entity node, std::string_view input, const std::vector<float> &value) {
    f.Do(OpInputOf(node, input, action::nodes::OpLiteral{value.size() == 1u ? mx::Type::Float : mx::Type::Color3, value | std::views::transform([](float v) { return std::bit_cast<uint32_t>(v); }) | std::ranges::to<std::vector>()}));
}
state::Entity Constant(GraphFixture &f, state::Entity material, const std::vector<float> &value) {
    const auto constant = f.Append(material, "constant");
    SetConstant(f, constant, "value", value);
    return constant;
}
void LinkInput(GraphFixture &f, state::Entity material, state::Entity from, PbrInput input) { f.Do(Link{material, from, f.Out(from), SurfaceNodeOf(f.R, material), uint16_t(input)}); }
state::Entity AddImage(Fixture &f, const std::filesystem::path &path) {
    f.Do(action::object::AddImage{path});
    return FindActiveNode(f.R);
}
// The slot of a new image node of the file.
uint32_t ImageSlot(Fixture &f, const std::filesystem::path &path) { return f.R.get<const ::Image>(AddImage(f, path)).Slot; }
// An image op reading the image's components of the type at the surface's first texture coordinates.
state::Entity Image(GraphFixture &f, state::Entity material, ImageRead read, mx::Type type) {
    const auto node = f.Append(material, "image");
    f.Do(OpInputOf(node, "default", action::nodes::OpLiteral{type, std::vector<uint32_t>(mx::Words(type))}));
    f.Do(OpInputOf(node, "file", read));
    return node;
}
// The normal a normal map holds at the surface point, mapped to [-1, 1].
state::Entity DecodedNormal(GraphFixture &f, state::Entity material, ImageRead read) {
    const auto multiply = f.Append(material, "multiply", {From("in1", Image(f, material, read, mx::Type::Vector3)), Literal("in2", 2.f)});
    return f.Append(material, "subtract", {From("in1", multiply), Literal("in2", 1.f)});
}

constexpr auto Offset(auto member) { return uint16_t(reinterpret_cast<std::size_t>(&(static_cast<const PBRMaterial *>(nullptr)->*member))); }
template<typename E> constexpr uint16_t Nested(auto member, auto inner) { return uint16_t(Offset(member) + reinterpret_cast<std::size_t>(&(static_cast<const E *>(nullptr)->*inner))); }
// A blended material, whose surfaces shade per fragment.
void Blend(Fixture &f, state::Entity material) {
    SetField(f, material, Offset(&PBRMaterial::AlphaMode), MaterialAlphaMode::Blend);
    SetField(f, material, uint16_t(Offset(&PBRMaterial::BaseColorFactor) + 3u * sizeof(float)), .5f);
}

// A material input a constant computes, the material field whose value the material also expresses it with, and another value of the field.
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
// Adds a mirror floor under the unit cube at the origin and traces the view's rays, whose reflections hit the cube.
void MirrorFloor(Fixture &f) {
    const auto floor = MaterialCube(f, primitive::Plane{.HalfExtents = {4, 4}}, {0, 0, -1.01f});
    SetField(f, floor, Offset(&PBRMaterial::MetallicFactor), 1.f);
    SetField(f, floor, Offset(&PBRMaterial::RoughnessFactor), .05f);
    f.Do(action::UpdateOf<&ViewportDisplay::RayTracing, &RayTracingSettings::Enabled>(FirstViewport(f.R), true));
}
// The view's image after eight ray-traced frames.
std::vector<std::byte> RayImage(Fixture &f) {
    const auto &image = Draw(f, 8).Targets.Screen->FinalColorImage;
    return ReadbackImageRgba8(f.R.Resources.get<const mtl::Context>(), image, 0, 0, image.Extent);
}
// The cube's position mapped into [0.25, 0.75] on each axis, by a multiply and an add.
state::Entity PositionColor(GraphFixture &f, state::Entity m) {
    const auto multiply = f.Append(m, "multiply", {From("in1", f.Append(m, "position")), Literal("in2", .25f)});
    return f.Append(m, "add", {From("in1", multiply), Literal("in2", .5f)});
}
// A cube whose graph stores its position as PositionColor maps it as the named attribute "tint" on the domain, displaying the store.
GraphDescription TintCube(AttributeDomain domain) {
    return {primitive::Cube{}, {{"position"}, {"multiply", {Literal("in2", .25f)}}, {"add", {Literal("in2", .5f)}}, {KindOf<StoreNamedAttribute>, {Named("tint"), Set<&StoreNamedAttribute::Domain>(domain)}}}, {{1, 2, 0, "in1"}, {2, 3, 0, "in1"}, {3, 4, 1}, {0, 4, 0}}, 4};
}
// A texture input a graph's image lookup computes, the material's texture slot that expresses it, and the file of the texture.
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
    // Sets the material's texture slot at the field.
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
             // The occlusion is one plus its strength times the texture's red channel less one.
             const auto subtract = f.Append(m, "subtract", {From("in1", Image(f, m, read, mx::Type::Float)), Literal("in2", 1.f)});
             return f.Append(m, "add", {From("in1", f.Append(m, "multiply", {From("in1", subtract), Literal("in2", .5f)})), Literal("in2", 1.f)});
         }},
        {"blended base_color", PbrInput::BaseColor, "NormalTangentTest_BaseColor.png", true, express_base_color, graph_base_color, Blend},
    };
}

// An edit of one side of a graph equivalence.
using Edit = std::function<void()>;
// One side's material, and its edit or an empty edit.
struct Built {
    state::Entity Material;
    Edit Change;
};
// Builds one side's scene.
using Side = std::function<Built(GraphFixture &)>;
// A scene rendered two ways: a reference, and a material's graph that computes the same inputs.
// The two render alike, and after their edits alike again and unlike before.
struct GraphEquivalence {
    std::string Name;
    Side Reference, Graphed;
    // Ray traces the view, with a mirror floor whose reflection rays hit the scene.
    bool Ray{};
    // Each image renders alike again after the shaders recompile.
    bool Recompile{};
    // The largest difference of a channel between the two images.
    // A blended pass's program called through a function table samples a texture with explicit gradients and the blended material with automatic mip selection, which round one level apart.
    int Tolerance{};
};

// The scene's material holding the case's value, and the material's graph computing the value while the material holds the other value.
// Without ray tracing, each side's edit sets the other value: the reference's field and the graph's constant, whose edit writes the value block the next frame's pattern pass reads.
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
// The cube of the case's setup.
std::function<state::Entity(GraphFixture &)> CaseCube(std::function<void(Fixture &, state::Entity)> setup) {
    return [setup](GraphFixture &f) {
        const auto material = MaterialCube(f);
        if (setup) setup(f, material);
        return material;
    };
}
// The cube holding the case's texture, and the cube's graph computing the input from the texture.
// Without ray tracing, the reference also expects the texture to change the cube's image.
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
// Materials of a stage that render alike, and the largest difference of a channel between their images.
struct AlikeMaterials {
    const char *Stage;
    std::vector<std::string> Names;
    int Tolerance;
};
const std::array<AlikeMaterials, 6> AlikeStages{{
    // Each normal map holds the normals of one height field in its own layout, which its scale and bias decode.
    {"external/usd-assets/test_assets/NormalsTextureBiasAndScale/NormalsTextureBiasAndScale.usda", {"RNormals", "RNormalsReversedX0BiasZ", "RNormalsReversedY"}, 2},
    // The values glTF packs in one texture's channels, and the same values in other textures and channels.
    {"tests/fixtures/usd/materials.usda", {"PackedOrm", "SplitOrm"}, 0},
    {"tests/fixtures/usd/materials.usda", {"PackedOpacity", "SplitOpacity"}, 0},
    // A color value tagged with a color space, and a texture of that color its material's ColorSpaceAPI tags with the space.
    {"tests/fixtures/usd/materials.usda", {"ValueLinAp1", "TaggedLinAp1"}, 0},
    {"tests/fixtures/usd/materials.usda", {"ValueSrgbP3", "TaggedSrgbP3"}, 0},
    // A color value, and the same value as a constant whose components two matrix inputs permute into place.
    {"tests/fixtures/usd/materials.usda", {"PlainColor", "TurnedColor"}, 0},
}};
std::vector<GraphEquivalence> GraphEquivalences() {
    std::vector<GraphEquivalence> rows;
    // A graph computing a constant renders as the material holding that constant does, also after a value edit of each.
    for (const auto &c : ConstantCases()) rows.push_back(ConstantRow(std::format("constant {}", c.Name), c, CaseCube(c.Setup), false));
    // A blended cube filling the view, whose front and back faces put two transparent fragments at each pixel, computes the inputs of every fragment.
    rows.push_back(ConstantRow("constant double-sided blended base_color", ConstantCases().front(), [](GraphFixture &f) {
        const auto material = MaterialCube(f);
        Blend(f, material);
        SetField(f, material, Offset(&PBRMaterial::DoubleSided), 1u);
        f.Do(action::UpdateOf<&Transform::S>(action::OnActive{}, vec3{6.f}));
        return material; }, false));
    // A smooth sphere filling the view renders as its material's preview does.
    rows.push_back(ConstantRow("constant sphere base_color", ConstantCases().front(), [](GraphFixture &f) {
        const auto material = MaterialCube(f, primitive::UVSphere{});
        f.Do(action::view::ZoomViewCamera{FirstViewport(f.R), .2f});
        f.Do(action::object::ShadeSelected{ShadeMode::Smooth});
        SetField(f, material, Offset(&PBRMaterial::RoughnessFactor), .4f);
        return material; }, false));
    // A texture input a graph's image lookup computes renders as the material holding the texture does.
    const auto textures = TextureCases();
    for (const auto &c : textures) rows.push_back(TextureRow(std::format("texture {}", c.Name), c, false));
    // A named UV read uses the same minification gradients as the first texture coordinate set.
    const auto tiled = [](bool named, bool blend) -> Side {
        return [=](GraphFixture &f) {
            auto source = primitive::CreateMesh(primitive::Cube{}, true);
            auto &uv = *source.Attrs.TexCoords0;
            std::vector<uint32_t> words;
            for (auto &value : uv.Values) {
                value *= vec2{64.f};
                words.push_back(std::bit_cast<uint32_t>(value.x));
                words.push_back(std::bit_cast<uint32_t>(1.f - value.y));
            }
            source.Attrs.Custom.push_back({AttributeNameOf("st4"), AttributeType::Vec2, std::move(words), uv.Domain});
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
    // A checkerboard over the cube's texture coordinates renders as the checkerboard one cell over with its colors swapped, also after a tiling edit of each.
    // The edit changes the image only where the coordinates vary over the cube.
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
    // With ray tracing, a mirror floor's reflection rays hit the cube, whose material's graph computes its inputs at the hits as its pixels' pattern does.
    // Each constant input of an opaque cube and a texture lookup render as the material holding them does, and a graph material's own field holds another value.
    // A reflection ray computes the inputs of its first surface only, so a blended cube's far side reads its data inputs.
    auto ray_cases = ConstantCases();
    // Glass traces through its volume, whose thickness the graph computes.
    ray_cases.push_back({"glass thickness", PbrInput::Thickness, Nested<Volume>(&PBRMaterial::Volume, &Volume::ThicknessFactor), {.5f}, {2.f}, [](Fixture &f, state::Entity m) {
                             SetField(f, m, Nested<Transmission>(&PBRMaterial::Transmission, &Transmission::Factor), 1.f);
                             SetField(f, m, Nested<Volume>(&PBRMaterial::Volume, &Volume::AttenuationDistance), .3f);
                             SetField(f, m, Nested<Volume>(&PBRMaterial::Volume, &Volume::AttenuationColor), vec3{.3f, .6f, .9f});
                         }});
    for (const auto &c : ray_cases) {
        if (!std::string_view{c.Name}.starts_with("blended")) rows.push_back(ConstantRow(std::format("ray constant {}", c.Name), c, CaseCube(c.Setup), true));
    }
    rows.push_back(TextureRow("ray texture base_color", textures.front(), true));
    // With ray tracing, a patterned cube renders as the material holding its computed constant in the ray paths beside the deferred hits.
    // A blended transmissive plane puts one blended surface on each camera ray, whose pixels trace through their own surface.
    // A shadow ray through a transmissive surface tints by its data inputs, so the plane computes its roughness, which no shadow reads.
    rows.push_back(ConstantRow("ray blended transmission", {"roughness", PbrInput::Roughness, Offset(&PBRMaterial::RoughnessFactor), {.35f}, {.9f}}, [](GraphFixture &f) {
        const auto material = MaterialCube(f, primitive::Plane{.HalfExtents = {1.5f, 1.5f}}, {0, 0, .5f});
        Blend(f, material);
        SetField(f, material, Nested<Transmission>(&PBRMaterial::Transmission, &Transmission::Factor), .7f);
        return material; }, true));
    // An opaque cube seen from inside a glass volume around the scene and the camera, which puts the camera inside a medium, leaves its surfaces to the rays.
    rows.push_back(ConstantRow("ray opaque layer", ConstantCases().front(), [](GraphFixture &f) {
        const auto material = MaterialCube(f);
        const auto glass = MaterialCube(f, primitive::Cube{.HalfExtents = {40, 40, 40}});
        SetField(f, glass, Nested<Transmission>(&PBRMaterial::Transmission, &Transmission::Factor), 1.f);
        SetField(f, glass, Nested<Volume>(&PBRMaterial::Volume, &Volume::ThicknessFactor), 1.f);
        SetField(f, glass, Offset(&PBRMaterial::RoughnessFactor), 0.f);
        SetField(f, glass, Offset(&PBRMaterial::DoubleSided), 1u);
        return material; }, true));
    // A material reading a named attribute a geometry graph stores on vertices or corners renders as a material computing the attribute's value itself, at pixels, at transparent fragments and at ray hits.
    // A value edit upstream of the store reaches the material's reads.
    // The opaque vertex row also recompiles its patterned materials' programs.
    for (const auto domain : {AttributeDomain::Vertex, AttributeDomain::Corner}) {
        for (const std::string_view mode : {"opaque", "blended", "ray"}) {
            // The cube whose graph stores the attribute, and its material's graph.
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
                // The graph stores the position at another offset.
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
    // Each stage's other materials render as its first material does on the cube and the stage's objects, also with ray tracing.
    for (const auto &alike : AlikeStages) {
        const auto drawn = [&alike](std::string name) -> Side {
            return [path = std::filesystem::path{MESHEDITOR_SOURCE_DIR} / alike.Stage, name](GraphFixture &f) {
                MaterialCube(f);
                f.Do(action::io::Load{path});
                const auto material = *std::ranges::find_if(f.R.view<const Material>(), [&](state::Entity e) { return f.R.get<const Material>(e).Name == name; });
                for (const auto mesh : SortedEntities(f.R.view<const EvaluatedMesh>())) f.Do(action::object::SetMaterialAssignment{0u, material, mesh});
                return Built{material, {}};
            };
        };
        for (const auto &name : alike.Names | std::views::drop(1)) {
            for (const bool ray : {false, true}) rows.push_back({.Name = std::format("{}{} as {}", ray ? "ray " : "", name, alike.Names.front()), .Reference = drawn(alike.Names.front()), .Graphed = drawn(name), .Ray = ray, .Tolerance = alike.Tolerance});
        }
    }
    return rows;
}
// The largest difference of a channel between two images.
int Difference(std::span<const std::byte> a, std::span<const std::byte> b) {
    int largest = 0;
    for (size_t i = 0; i < a.size(); ++i) largest = std::max(largest, std::abs(int(a[i]) - int(b[i])));
    return largest;
}
// Each row's graphed side renders as its reference, before and after their edits, and its reference's edit changes its image.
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
                    edit();
                    show();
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

// The image node of the file's name.
state::Entity ImageNamed(const Fixture &f, std::string_view file) {
    for (const auto [e, image] : f.R.view<const ::Image>().each())
        if (image.Name == file) return e;
    return state::Null;
}
// Loads the file, and gives the inputs and textures the load reports, which its replay reports again.
std::vector<std::string> LoadReporting(Fixture &f, const std::filesystem::path &path) {
    expect(project::Do(*f.P, action::MakeAction(action::io::Load{path})).has_value());
    auto &messages = f.R.Resources.get<action::Errors>().Messages;
    const auto reported = std::exchange(messages, {});
    std::string why;
    expect(f.P->Audit(why));
    messages.clear();
    return reported;
}
// Writes the text to the file and loads it, which reports nothing.
void LoadText(Fixture &f, const std::filesystem::path &path, std::string_view text) {
    expect(File::WriteAtomic(path, std::as_bytes(std::span{text})).has_value());
    expect(LoadReporting(f, path).empty());
}
// Writes the source's material as a MaterialX document in the folder and loads it, makes every mesh's first primitive draw the loaded material, and gives that material, or none when the write fails.
// The material written as MaterialX and loaded again is the same material, by its document and the primvar names it reads.
std::optional<state::Entity> LoadMaterialX(GraphFixture &f, const std::filesystem::path &dir, const Fixture &source, state::Entity source_material) {
    const auto text = WriteMaterialX(source.R, source_material);
    expect(text.has_value());
    if (!text) return {};
    LoadText(f, dir / "material.mtlx", *text);
    const auto material = NewestMaterial(f);
    for (const auto mesh : SortedEntities(f.R.view<const EvaluatedMesh>())) f.Do(action::object::SetMaterialAssignment{0u, material, mesh});
    const auto document = MaterialXOf(f.R, material, f.R.Resources.get<const MaterialRecords>().GetSpan<PBRMaterial>()[MaterialIndexOf(f.R, material)]);
    const auto rewritten = WriteMaterialX(f.R, material);
    expect(document.has_value() && rewritten.has_value());
    if (!document || !rewritten) return material;
    LoadText(f, dir / "again.mtlx", *rewritten);
    const auto again = NewestMaterial(f);
    const auto uv_sets = [&](state::Entity m) {
        const auto *sets = f.R.try_get<const MaterialUvSets>(m);
        return sets ? sets->Names : std::vector<std::string>{};
    };
    expect(again != material && MaterialXOf(f.R, again, f.R.Resources.get<const MaterialRecords>().GetSpan<PBRMaterial>()[MaterialIndexOf(f.R, again)]) == document && uv_sets(again) == uv_sets(material));
    return material;
}

// The water bottle sample, scaled to the view, whose first primitive draws a new material, and a hidden copy of the bottle, whose mesh draws the material too.
// Each mesh's texture coordinates are unique to each point, which the export bakes over.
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
// A material whose graph computes one input of each case, a layered graph of several nodes reading the position, a noise and a texture, or a read of a named attribute, or whose record reads textures, on a scene whose meshes draw it.
struct ExportCase {
    std::string Name;
    // Sets the material's values and adds the textures its graph reads, in both scenes that build the graph.
    std::function<void(Fixture &, state::Entity)> Values;
    // Builds the graph the harness gives the material, before the image both renders compare, or none for a material without a graph.
    std::function<void(GraphFixture &, state::Entity)> Graph;
    // The baked copies of the material the export writes: one that every mesh drawing the material shares where its inputs read nothing of a mesh, and else one for each mesh.
    uint32_t Copies{1u};
    // Builds the scene and returns its material.
    std::function<state::Entity(GraphFixture &)> Scene{MaterialBottles};
    // Sets the values the case's input renders with, some of which gltf_pbr has no input for, so the loaded document's material takes them again.
    std::function<void(Fixture &, state::Entity)> Setup{};
    // glTF holds the computed input, which an OpenPbr-only input is not.
    bool Gltf{true};
};
std::vector<ExportCase> ExportCases() {
    std::vector<ExportCase> cases;
    for (const auto &c : ConstantCases()) {
        cases.push_back({.Name = c.Name, .Values = [c](Fixture &f, state::Entity m) {
                             if (c.Setup) c.Setup(f, m);
                             SetValue(f, m, c.Field, c.Other); }, .Graph = [c](GraphFixture &f, state::Entity m) { LinkInput(f, m, Constant(f, m, c.Value), c.Input); }, .Setup = c.Setup, .Gltf = c.Input < PbrInput::SubsurfaceWeight});
    }
    const auto textures = [](Fixture &f, state::Entity) {
        AddImage(f, Textures / "NormalTangentTest_BaseColor.png");
        AddImage(f, Textures / "NormalTangentTest_Normal.png");
    };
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
    // A material's bake reads a named attribute a geometry graph stores on vertices or corners at each texel's corners, for each mesh.
    for (const auto domain : {AttributeDomain::Vertex, AttributeDomain::Corner}) {
        cases.push_back({
            .Name = std::format("attribute {}", domain == AttributeDomain::Vertex ? "vertex" : "corner"),
            .Graph = [](GraphFixture &f, state::Entity m) { LinkInput(f, m, f.Append(m, "geompropvalue", {Literal("default", vec3{}), Text("geomprop", "tint")}), PbrInput::BaseColor); },
            .Copies = 2u,
            .Scene = [domain](GraphFixture &f) {
                const auto material = MaterialBottles(f);
                // Each bottle's graph stores its position as PositionColor maps it as the named attribute "tint" on the domain.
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
    // A mesh without texture coordinates exports the material's values, which its graph computes too.
    cases.push_back({
        .Name = "unbaked base_color",
        .Values = [](Fixture &f, state::Entity m) { SetValue(f, m, Offset(&PBRMaterial::BaseColorFactor), {.2f, .5f, .8f}); },
        .Graph = [](GraphFixture &f, state::Entity m) { LinkInput(f, m, Constant(f, m, {.2f, .5f, .8f}), PbrInput::BaseColor); },
        .Copies = 0u,
        .Scene = [](GraphFixture &f) {
            f.AddSourced({.Data = primitive::CreateMesh(primitive::Cube{}).Data, .FlatShaded = true});
            return ActiveMaterial(f); },
    });
    // A material whose scalar textures read other textures and channels than glTF packs them into exports them packed.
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

// The names of the materials no primitive of a mesh draws, other than an imported glTF default material, in name order.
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
// A material's graph exported to glTF bakes its computed inputs to textures, and the imported scene renders within four levels of the material's image.
// An input glTF does not hold exports without its bake, which the save reports.
// The export writes the material's baked copies, and writes the material itself only where a mesh draws it without a bake, so every material the import holds that no primitive draws is one no primitive of the document draws.
// The material written as a MaterialX document and loaded renders the same image.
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
                // The save reports each mesh without texture coordinates, which exports the material's values.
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
} // namespace

// Whether the image's first channel sums higher than its third.
bool FirstStronger(std::span<const std::byte> pixels) {
    uint64_t first = 0, third = 0;
    for (size_t i = 0; i + 4u <= pixels.size(); i += 4u) {
        first += uint8_t(pixels[i]);
        third += uint8_t(pixels[i + 2u]);
    }
    return first > third;
}
// The mean difference of a byte between two images of one size.
float MeanDifference(std::span<const std::byte> a, std::span<const std::byte> b) {
    uint64_t sum = 0;
    for (size_t i = 0; i < a.size(); ++i) sum += uint64_t(std::abs(int(a[i]) - int(b[i])));
    return float(sum) / float(a.size());
}
// The preview's image of the material, or of the first output of the node at the path in its graph, after the frames a UI would draw it in.
std::vector<std::byte> PreviewImage(Fixture &f, state::Entity material, std::span<const state::Entity> path = {}) {
    f.P->Settle();
    const mtl::Texture *image{};
    // The preview draws once the pipelines it shades with have compiled.
    for (int frame = 0; frame < 8; frame += image != nullptr) {
        image = ShowMaterialPreview(f.R, material, path, {96u, 96u});
        SubmitViewports(f.R);
        WaitForRender(f.R);
    }
    return ReadbackImageRgba8(f.R.Resources.get<const mtl::Context>(), *image, 0, 0, image->Extent);
}
// A material's preview draws it on each shape, each with its own image, and follows the material's edits.
// A graph's read of a named attribute resolves on the preview's shape, which stores none, so it shows the read's default.
// The document's bytes, sampler anisotropy and replay stay as they were.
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
            // A viewport image holds blue first, and the material is red.
            expect(!FirstStronger(shapes.back()));
        }
        for (size_t a = 0; a < shapes.size(); ++a)
            for (size_t b = a + 1u; b < shapes.size(); ++b) expect(shapes[a] != shapes[b]);
        SetField(f, material, Offset(&PBRMaterial::BaseColorFactor), vec4{.1f, .1f, .9f, 1.f});
        expect(FirstStronger(PreviewImage(f, material)));
        // The document's cube stores "tint", and its anisotropic filtering leaves its default.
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
// A node's preview draws its first output as a color at the shape's center, through the sRGB transfer: a number as a gray, and a vector's first three components as red, green and blue.
// A node without such an output has no preview, and the material's preview draws lit again afterwards.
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
                // A viewport image holds blue first.
                expect(std::abs(int(center[2u - c]) - int(std::lround(encoded * 255.f))) <= 1) << std::format("type {} channel {}: {} for {}", uint32_t(value.Type), c, int(center[2u - c]), std::lround(encoded * 255.f));
            }
        }
        const std::array surface{SurfaceNodeOf(f.R, material)};
        expect(!HasPreviewValue(f.R, material, surface));
        // The material's preview draws lit again, as its first image within the noise of its rays.
        expect(MeanDifference(PreviewImage(f, material), lit) < 2.f);
        f.Audit();
        f.ValidateReplay();
    };
}

// Each material of MaterialX's example documents of the shaders MeshEditor translates and of the material fixture stage loads without a report, finds every texture it reads, and renders in raster and ray traced views with the lobes its values make live.
// Written as MaterialX and loaded again, it is the same document and renders the same image.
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
            // The scene that loads each written material holds the document's objects too.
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
                for (const auto mesh : SortedEntities(f.R.view<const EvaluatedMesh>())) f.Do(action::object::SetMaterialAssignment{0u, material, mesh});
                const auto image = f.Image();
                f.Do(action::UpdateOf<&ViewportDisplay::RayTracing, &RayTracingSettings::Enabled>(viewport, true));
                expect(!f.Image().empty());
                f.Do(action::UpdateOf<&ViewportDisplay::RayTracing, &RayTracingSettings::Enabled>(viewport, false));
                if (LoadMaterialX(h, document_scratch.Dir.Path, f, material)) expect(h.Image() == image) << f.R.get<const Material>(material).Name;
            }
        };
    }
}

// A kernel that integrates each OpenPBR lobe over the hemisphere at a roughness and view cosine, by quadrature and by its own samples.
// Each case writes the integrals of the EON lobe of a white and a half-gray color with their closed-form albedos, of the fuzz distribution and its cosine moment, the sampled estimates of the gray EON albedo and of the fuzz cosine moment, the largest relative difference of a fuzz sample's probability from its distribution, and the relative error of the F82-tint Fresnel at its tint angle.
// It then writes the GGX lobe's integrals against the weights of F0, F90 and the F82-tint coefficient in the tinted Fresnel, sampled by the lobe's half vectors, and the albedo table's three terms.
constexpr std::string_view LobeKernel{R"(
inline uint LobeHash(uint x) {
    x ^= x >> 16; x *= 0x7feb352du; x ^= x >> 15; x *= 0x846ca68bu; x ^= x >> 16;
    return x;
}
// The GGX lobe's value times the cosine, without its Fresnel factor, as the shader evaluates it.
inline float GgxLobe(float alpha, float NdotL, float NdotV, float NdotH) {
    const float a2 = alpha * alpha, h2 = NdotH * NdotH, d = a2 / (M_PI_F * (1.0f - h2 + a2 * h2) * (1.0f - h2 + a2 * h2));
    const auto g1 = [&](float x) { return 2.0f / (1.0f + sqrt(1.0f + a2 * (1.0f / (x * x) - 1.0f))); };
    return NdotL > 0.0f ? d * g1(NdotV) * g1(NdotL) / (4.0f * NdotV) : 0.0f;
}
kernel void LobeIntegrals(uint i [[thread_position_in_grid]], device const float2 *cases [[buffer(0)]], device float *out [[buffer(1)]], texture2d_array<float> lut [[texture(0)]]) {
    const float roughness = cases[i].x, mu = cases[i].y;
    const float3 v{sqrt(1.0f - mu * mu), 0.0f, mu};
    const float2 inverse = ZeltnerInverse(mu, roughness);
    // The polar steps are dense at grazing angles, where a smooth fuzz lobe peaks.
    constexpr uint Polar = 2048u, Azimuth = 512u;
    float white = 0.0f, gray = 0.0f, fuzz = 0.0f, fuzz_cosine = 0.0f;
    for (uint t = 0u; t < Polar; ++t) {
        const float x = (float(t) + 0.5f) / float(Polar), c = x * x, s = sqrt(1.0f - c * c);
        const float dw = 2.0f * x / float(Polar) * 2.0f * M_PI_F / float(Azimuth);
        for (uint p = 0u; p < Azimuth; ++p) {
            const float phi = 2.0f * M_PI_F * (float(p) + 0.5f) / float(Azimuth);
            const float3 l{s * cos(phi), s * sin(phi), c};
            white += EonValue(float3(1.0f), roughness, c, mu, dot(l, v)).x * dw;
            gray += EonValue(float3(0.5f), roughness, c, mu, dot(l, v)).x * dw;
            const float d = ZeltnerDistribution(l, inverse);
            fuzz += d * dw;
            fuzz_cosine += d * c * dw;
        }
    }
    constexpr uint Samples = 1u << 18;
    float gray_sampled = 0.0f, fuzz_sampled = 0.0f, mismatch = 0.0f;
    for (uint k = 0u; k < Samples; ++k) {
        const uint h = LobeHash(i * Samples + k);
        const float2 u{(float(k) + 0.5f) / float(Samples), float(h >> 8) / 16777216.0f};
        const float radius = sqrt(u.x), phi = 2.0f * M_PI_F * u.y;
        const float3 l{radius * cos(phi), radius * sin(phi), sqrt(max(0.0f, 1.0f - u.x))};
        gray_sampled += EonValue(float3(0.5f), roughness, l.z, mu, dot(l, v)).x / (max(l.z, 1e-7f) / M_PI_F);
        float pdf;
        const float3 w = ZeltnerSample(u, inverse, pdf);
        fuzz_sampled += w.z;
        const float d = ZeltnerDistribution(w, inverse);
        if (d > 1e-4f) mismatch = max(mismatch, abs(pdf - d) / d);
    }
    const float3 f0(0.5f, 0.2f, 0.9f), tint(0.3f, 1.0f, 0.6f);
    const float3 tinted = F82Fresnel(f0, float3(1), F82Coefficient(f0, float3(1), tint), 1.0f / 7.0f), schlick = F82Fresnel(f0, float3(1), float3(0), 1.0f / 7.0f) * tint;
    // The half vector of each sample has the GGX distribution times its cosine, and reflects the view direction.
    const float alpha = max(roughness * roughness, 1e-3f);
    float3 terms(0.0f);
    for (uint k = 0u; k < Samples; ++k) {
        const uint h = LobeHash(i * Samples + k + 0x9e3779b9u);
        const float2 u{(float(k) + 0.5f) / float(Samples), float(h >> 8) / 16777216.0f};
        const float t2 = alpha * alpha * u.x / (1.0f - u.x), c = 1.0f / sqrt(1.0f + t2), s = sqrt(max(0.0f, 1.0f - c * c)), phi = 2.0f * M_PI_F * u.y;
        const float3 m{s * cos(phi), s * sin(phi), c};
        const float VdotH = dot(v, m);
        if (VdotH <= 0.0f) continue;
        const float3 l = 2.0f * VdotH * m - v;
        if (l.z <= 0.0f) continue;
        const float d = alpha * alpha / (M_PI_F * (1.0f - c * c + alpha * alpha * c * c) * (1.0f - c * c + alpha * alpha * c * c));
        const float weight = GgxLobe(alpha, l.z, mu, c) * 4.0f * VdotH / (d * c);
        const float x = 1.0f - VdotH, x5 = x * x * x * x * x;
        terms += weight * float3(1.0f - x5, x5, VdotH * x5 * x);
    }
    terms /= float(Samples);
    constexpr sampler linear(coord::normalized, address::clamp_to_edge, filter::linear);
    const float3 table = lut.sample(linear, float2(roughness, sqrt(saturate(1.0f - mu))) * (63.0f / 64.0f) + (0.5f / 64.0f), 1u, level(0)).xyz;
    device float *o = out + i * 16u;
    o[0] = white; o[1] = EonAlbedo(float3(1.0f), roughness, mu).x; o[2] = gray; o[3] = EonAlbedo(float3(0.5f), roughness, mu).x;
    o[4] = fuzz; o[5] = fuzz_cosine; o[6] = gray_sampled / float(Samples); o[7] = fuzz_sampled / float(Samples);
    o[8] = mismatch; o[9] = max3(abs(tinted.x - schlick.x), abs(tinted.y - schlick.y), abs(tinted.z - schlick.z)) / max3(schlick.x, schlick.y, schlick.z);
    o[10] = terms.x; o[11] = terms.y; o[12] = terms.z; o[13] = table.x; o[14] = table.y; o[15] = table.z;
}
)"};

// Each OpenPBR lobe conserves energy over roughness and view angle: the white EON lobe integrates to one, the EON lobe's integral is its closed-form albedo, and the fuzz distribution integrates to one.
// Each lobe's sampling converges to its integral, the fuzz sample's probability is its distribution, and the F82-tint Fresnel is the tinted Schlick Fresnel at its tint angle.
// The tinted GGX lobe's reflected energy is the albedo table's F0, F90 and F82-tint terms, and a white base of any tint reflects at most all the light.
void OpenPbrLobes(GraphFixture &f) {
    boost::ut::test("openpbr lobe furnace and sampling") = [&f] {
        const auto &ctx = f.R.Resources.get<const mtl::Context>();
        std::vector<std::array<float, 2>> cases;
        for (const float roughness : {0.f, .1f, .3f, .5f, .7f, 1.f}) {
            for (const float mu : {.05f, .2f, .4f, .6f, .8f, 1.f}) cases.push_back({roughness, mu});
        }
        const mtl::AutoreleaseScope pool;
        const auto text = msl::Load(std::filesystem::path{MESHEDITOR_SOURCE_DIR} / "src/shaders", "OpenPbrLobes.h").Text + std::string{LobeKernel};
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
        const mtl::ResidentBuffer inputs{ctx, cases.size() * sizeof(cases[0])}, outputs{ctx, cases.size() * 16u * sizeof(float)};
        std::memcpy(inputs.Contents().data(), cases.data(), cases.size() * sizeof(cases[0]));
        auto command = ctx.Begin();
        {
            mtl::PassChain passes{command};
            const auto encoder = passes.BeginCompute("Lobes");
            encoder->setComputePipelineState(pipeline.get());
            command.SetAddress(inputs.Address(), 0u);
            command.SetAddress(outputs.Address(), 1u);
            command.SetTexture(*f.R.Resources.get<const GpuBuffers>().EeveeLut, 0u);
            encoder->dispatchThreads(MTL::Size{cases.size(), 1u, 1u}, MTL::Size{std::min<size_t>(cases.size(), 32u), 1u, 1u});
        }
        expect(ctx.Run(std::move(command)).Error.empty());
        const auto *out = reinterpret_cast<const float *>(outputs.Contents().data());
        for (size_t i = 0; i < cases.size(); ++i) {
            const auto *o = out + i * 16u;
            const auto at = std::format("roughness {} cosine {}", cases[i][0], cases[i][1]);
            expect(std::abs(o[0] - 1.f) < 5e-3f && std::abs(o[1] - 1.f) < 1e-5f) << at;
            expect(std::abs(o[2] - o[3]) < 5e-3f) << at;
            expect(std::abs(o[4] - 1.f) < 1e-2f) << at;
            expect(std::abs(o[6] - o[3]) < 1e-2f) << at;
            expect(std::abs(o[7] - o[5]) < 1e-2f) << at;
            expect(o[8] < 1e-3f) << at;
            expect(o[9] < 1e-5f) << at;
            // The table stores half floats, which round its terms by up to two thousandths.
            expect(std::abs(o[10] - o[13]) < 1e-2f && std::abs(o[11] - o[14]) < 1e-2f && std::abs(o[12] - o[15]) < 1.5e-3f) << at;
            // A white base's F82-tint coefficient is (1 - tint) * 7 / (6/7)^6, which the tint of one makes zero.
            constexpr float F = 6.f / 7.f, F6 = F * F * F * F * F * F;
            for (const float tint : {0.f, .5f, 1.f}) {
                const float b = (1.f - tint) * 7.f / F6;
                expect(o[10] + o[11] - b * o[12] <= 1.f + 1e-3f && o[13] + o[14] - b * o[15] <= 1.f + 2e-3f) << at << tint;
            }
        }
    };
}

void TestMaterialGraphs() {
    if (!Render) return;
    GraphFixture f, g, h;
    Equivalences(f);
    MaterialPreviews(f);
    ValuePreviews(f);
    ExportRoundTrips(f, g, h);
    MaterialXDocuments(f, h);
    OpenPbrLobes(f);
}
