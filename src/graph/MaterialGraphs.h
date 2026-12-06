#pragma once

#include "animation/AnimationData.h"
#include "gpu/MaterialPattern.h"
#include "graph/Cook.h"
#include "materialx/Library.h"
#include "ops/Compile.h"
#include "render/Image.h"
#include "state/Entity.h"

#include <optional>
#include <vector>

struct PBRMaterial;
namespace state {
struct Registry;
} // namespace state
namespace usd {
struct KeptPrim;
} // namespace usd

namespace graph {
// Derived on a material entity whose graph links a Surface input: the program the linked inputs compile to on the surface domain, which graphs of the same shape share.
// Program is its index in the program registry, or none where a node of the graph faults.
// Base is the word of the material's op value block the program reads its values from, and Images the read of a document image each slot of its image table holds.
// AlphaImages holds the document images whose alpha the program reads.
// Attributes holds the named attributes the program reads, by attribute table slot.
struct MaterialProgram {
    std::optional<uint32_t> Program;
    uint32_t Needs{}, Inputs{}, Words{}, Base{};
    std::vector<ImageRead> Images;
    std::vector<state::Entity> AlphaImages;
    std::vector<ops::Attribute> Attributes;
    // Where the program computes its alpha as a read of UDIM tiles, the read, whose tiles' slots index Images.
    std::optional<std::pair<PatternAlpha, std::vector<PatternAlphaTile>>> Alpha;
};

void RegisterMaterialGraphHandlers(state::Registry &);
// Notes that a literal of a material's graph, or of a subgraph a graph may use, changed, which the previews show.
void NoteMaterialValues(state::Registry &);
// Writes the patterns again, whose image tables hold the textures of the images, which changed.
void NotePatternImages(state::Registry &, std::span<const state::Entity> images);
// A count that advances when a settle pass finds a graph, a material record or a texture changed, which a preview of a material shows.
uint64_t MaterialsRevision(const state::Registry &);
// Whether the node at `path` in the material's graph has a first output a preview can show as a color.
// The answer for the node last asked about is kept until the materials revision advances.
bool HasPreviewValue(state::Registry &, state::Entity material, std::span<const state::Entity> path);
// Makes the default record of `borrower`, which draws the registry's materials, compute its base color as the first output of the node at `path` in the material's graph.
// The default record computes nothing for an empty path and for a node whose output has no color or whose program faults.
void ShowNodeValue(state::Registry &, state::Registry &borrower, state::Entity material, std::span<const state::Entity> path);
// The name of a Surface input in the shader of the record's model: gltf_pbr's, or open_pbr_surface's, which is empty for an input open_pbr_surface lacks.
std::string_view SurfaceInputName(PbrInput, bool open_pbr);
struct MaterialXInputChannel {
    uint32_t Node, Port;
    ChannelTarget Target;
};
struct MaterialXAuthoring {
    std::vector<MaterialXInputChannel> Channels;
    std::map<uint32_t, const usd::KeptPrim *> ShaderMetadata;
};
// The material as a MaterialX document: its graph's op nodes as MaterialX nodes, a graph output for each linked Surface input, and the record's values for the shader inputs no output computes.
// The shader is surface_unlit for an unlit record, open_pbr_surface for an OpenPbr record, and else gltf_pbr.
// An input a texture of the material scales reads a graph output of the texture's image node, under its coordinate set, texture transform, sampler address modes and channel.
// A texture whose transform a channel of the material's animations keys holds its transform's nodes at any value, so the document's shape is the same at every time.
// A subgraph's nodes are written in place of the subgraph node, and a blur reads as its input, as the material computes them.
std::expected<mx::MaterialDocument, std::string> MaterialXOf(const state::Registry &, state::Entity material, const PBRMaterial &record, MaterialXAuthoring *authoring = nullptr);
// The MaterialX document text of the material, holding the subgraphs of MeshEditor's own nodes it uses.
std::expected<std::string, std::string> WriteMaterialX(const state::Registry &, state::Entity material);
// An input a material's node graph computes, evaluated at each texel of a Width by Height grid: over the first texture coordinates of Mesh, or with a null Mesh over the unit square of texture coordinates, where the input's values depend on no mesh.
// Texels holds Components floats per texel, row by row from the top, in the material's units.
struct BakedInput {
    PbrInput Input;
    state::Entity Mesh;
    uint32_t Width, Height, Components;
    std::vector<float> Texels;
};
// The inputs a material's graph computes for a mesh that draws it and has texture coordinates.
// The meshes that draw a material share its inputs that depend on no mesh, and no input shares its texture with an input that holds a texture of its own, as BakeConflict tells.
struct BakedMaterial {
    state::Entity Material, Mesh;
    std::vector<std::shared_ptr<const BakedInput>> Inputs;
};
// The baked inputs of the materials whose graphs compute inputs, by mesh that draws one, and a message for each material, input or mesh that exports the material's values in place of a bake.
struct MaterialBake {
    std::vector<BakedMaterial> Materials;
    std::vector<std::string> Unbaked;
};
// The inputs each material's graph computes, baked at `size` by `size` texels.
// An input that reads nothing of a mesh but its first texture coordinates bakes once over the unit square, by the program on the UV domain, for every mesh drawing the material.
// Another bakes over the first texture coordinates of each mesh drawing the material, by the program on the texel domain, where every texel beyond the layout takes the value at the nearest point of the layout, so each mip level of the texture holds the layout's values.
// A mesh without texture coordinates, an input whose node does not evaluate on texels, and a material whose inputs conflict with its textures bake nothing and are listed.
// An input the export's flat surface does not hold is listed too, naming that surface by `surface_format`, as in "glTF", and its writer by `exported`, as in "it exports".
MaterialBake BakeMaterialInputs(state::Registry &, uint32_t size, std::string_view surface_format, std::string_view exported);
// Compiles the graph of each material whose graph changed, keeps the faults of its nodes, and writes every material's pattern where any computes inputs.
void SettleMaterialGraphs(state::Registry &);
// Replaces the program registry and its drivers, and compiles every material's graph into the new registry.
void ResetPrograms(state::Registry &);
} // namespace graph
