#include "graph/MaterialGraphs.h"
#include "SortUnique.h"
#include "Variant.h"
#include "animation/Clips.h"
#include "animation/Fields.h"
#include "animation/Keying.h"
#include "gltf/GltfScene.h"
#include "graph/OpNodes.h"
#include "mesh/Mesh.h"
#include "mesh/MeshComponents.h"
#include "mesh/MeshStore.h"
#include "metal/Dispatch.h"
#include "metal/Gpu.h"
#include "ops/Evaluate.h"
#include "ops/TextureGraph.h"
#include "project/Assets.h"
#include "render/GpuBuffers.h"
#include "render/Image.h"
#include "render/MaterialComponents.h"
#include "render/MaterialPatterns.h"
#include "render/RenderChanges.h"
#include "render/RenderStores.h"
#include "scene/Entity.h"
#include "state/Registry.h"
#include "timeline/Timeline.h"
#include "usd/Kept.h"
#include "viewport/ViewportEvents.h"

#include <format>

namespace graph {
// The materials whose graphs changed, the meshes' nodes among them, and anything else every pattern reads: the material records and the document's textures.
// Meshes holds the meshes whose records or material assignments changed, whose named attributes a pattern may read.
// Revision counts the changes of anything a preview shows.
struct MaterialGraphChanges {
    state::DirtySet Changed, Meshes;
    uint64_t Revision{};
    // In a registry that borrows its shading, the owner's revision its pattern records hold.
    uint64_t Borrowed{~uint64_t{0}};
    // In a registry that borrows its shading, the program that computes the base color of its default record, and the material whose value block the program reads.
    struct ValueProgram {
        state::Entity Material;
        MaterialProgram Program;
    };
    std::optional<ValueProgram> Value;
    // Whether the node HasPreviewValue last asked about has a value, as of the revision.
    struct PreviewValue {
        state::Entity Material;
        std::vector<state::Entity> Path;
        uint64_t Revision;
        bool Value;
    };
    std::optional<PreviewValue> Checked;
};

namespace {
// The attribute table of a material's program on the weighted domain at record `id`, which reads each named attribute of its name and storage type the record holds.
std::vector<OpAttributeRef> MaterialAttributes(const MeshStore &meshes, uint32_t id, ops::Domain domain, std::span<const ops::Attribute> attributes) {
    const auto found = attributes | std::views::transform([&](const ops::Attribute &attribute) {
                           const auto held = meshes.FindAttribute(id, attribute.Name);
                           return held != InvalidOffset && meshes.GetAttribute(held).Type == ops::StorageOf(attribute.Type) ? held : InvalidOffset;
                       }) |
        std::ranges::to<std::vector>();
    return ops::AttributeTable(meshes, domain, found);
}

// The open_pbr_surface input of each Surface input in an OpenPbr record, which is empty for an input open_pbr_surface lacks.
constexpr std::array<std::string_view, uint32_t(PbrInput::Count)> OpenPbrInputNames{
    "base_color",
    "base_metalness",
    "specular_roughness",
    "geometry_normal",
    "",
    "specular_weight",
    "specular_color",
    "geometry_opacity",
    "thin_film_weight",
    "thin_film_thickness",
    "fuzz_color",
    "fuzz_roughness",
    "coat_weight",
    "coat_roughness",
    "geometry_coat_normal",
    "emission_color",
    "",
    "specular_roughness_anisotropy",
    "",
    "subsurface_weight",
    "subsurface_color",
    "coat_color",
    "specular_ior",
};
// The type of a Surface input's computed value, from its socket's types.
constexpr mx::Type SurfaceInputType(uint32_t socket) {
    const auto types = detail::SurfaceSockets[socket].Types;
    return types == detail::Float ? mx::Type::Float : types == detail::Normal3 ? mx::Type::Vector3 :
                                                                                 mx::Type::Color3;
}
// A pattern's words hold three for each input whose socket takes more than a float, and one for each other.
static_assert(std::size(detail::SurfaceSockets) == uint32_t(PbrInput::Count));
static_assert([] {
    uint32_t triples = 0u;
    for (uint32_t s = 0; s < uint32_t(PbrInput::Count); ++s) triples |= uint32_t(detail::SurfaceSockets[s].Types != detail::Float) << s;
    return triples == PbrInputTriples;
}());

// The material's graph planned and laid out, its Surface node, and the linked Surface inputs by socket with the op output each reads, where the output has a value.
struct SurfaceLinks {
    CookPlan Plan;
    OpLayout Layout;
    uint32_t Surface;
    std::vector<std::pair<uint32_t, uint16_t>> Outputs;
    std::vector<uint16_t> Sockets;
};
SurfaceLinks LinksOf(const state::Registry &r, state::Entity material) {
    SurfaceLinks links{.Plan = Plan(r, material)};
    const auto &plan = links.Plan;
    links.Layout = LayoutOf(r, plan);
    links.Surface = IndexOf(plan, SurfaceNodeOf(r, material));
    for (uint16_t s = 0; links.Surface != NoNode && s < uint32_t(PbrInput::Count); ++s) {
        const auto &link = plan.Inputs[plan.InputFirst[links.Surface] + s];
        if (link.FromNode == NoNode || !IsInlineOp(r, plan, link.FromNode) || !OutputType(r, plan, links.Layout, link.FromNode, link.FromSocket)) continue;
        links.Outputs.emplace_back(link.FromNode, link.FromSocket);
        links.Sockets.push_back(s);
    }
    return links;
}
std::vector<uint32_t> FiltersOf(const state::Registry &r, const CookPlan &plan) {
    std::vector<uint32_t> filters;
    for (uint32_t n = 0; n < plan.Nodes.size(); ++n)
        if (IsFilterOp(r, plan, n)) filters.push_back(n);
    return filters;
}

// Makes the graph's output `output` read its value converted to the type, by a convert node of plan node `node`.
void ConvertOutput(OpGraph &graph, size_t output, mx::Type type, uint32_t node) {
    graph.Graph.Nodes.push_back({.Op = std::string{"convert"}, .Output = type, .Inputs = {{"in", graph.Graph.Outputs[output]}}});
    graph.Nodes.push_back(node);
    graph.Graph.Outputs[output] = {uint32_t(graph.Graph.Nodes.size() - 1u), 0u};
}
// The graph computing the outputs for the Surface sockets, each converted to its input's type.
OpGraph SurfaceGraph(const state::Registry &r, const CookPlan &plan, const OpLayout &layout, std::span<const std::pair<uint32_t, uint16_t>> outputs, std::span<const uint16_t> sockets, uint32_t surface) {
    auto graph = OpGraphOf(r, plan, layout, outputs, FiltersOf(r, plan));
    for (size_t o = 0; o < outputs.size(); ++o) {
        const auto target = SurfaceInputType(sockets[o]);
        if (*OutputType(r, plan, layout, outputs[o].first, outputs[o].second) != target) ConvertOutput(graph, o, target, surface);
    }
    return graph;
}

// The nodes that compute each component of an output from the same component of each input of the output's type.
constexpr std::array<std::string_view, 23> ComponentwiseNodes{"add", "subtract", "multiply", "divide", "modulo", "fract", "absval", "sign", "floor", "ceil", "round", "power", "safepower", "sqrt", "exp", "ln", "min", "max", "clamp", "mix", "invert", "smoothstep", "remap"};
// Whether the graph reads the alpha of each slot of its image table.
// An image node reads the alpha where its consumers take its fourth component, and every other node reading an image reads all of it.
// A node takes of each linked input the components its kind relates to those its consumers take of its outputs, and else every component.
std::vector<bool> ReadsImageAlpha(const ops::Graph &graph, size_t slots) {
    const auto &lib = mx::Libraries();
    constexpr uint32_t All = ~0u, Alpha = 1u << 3u;
    // A bit per component of each node output that a consumer takes.
    std::vector<std::vector<uint32_t>> taken(graph.Nodes.size());
    const auto take = [&](const ops::Link &link, uint32_t components) {
        auto &outputs = taken[link.Node];
        if (outputs.size() <= link.Output) outputs.resize(link.Output + 1u);
        outputs[link.Output] |= components;
    };
    for (const auto &output : graph.Outputs) take(output, All);
    std::vector<bool> alpha(slots);
    for (auto n = graph.Nodes.size(); n-- > 0;) {
        const auto &outputs = taken[n];
        uint32_t any = 0;
        for (const auto components : outputs) any |= components;
        if (!any) continue;
        const auto &node = graph.Nodes[n];
        const auto *declaration = std::get_if<uint32_t>(&node.Op);
        const auto *d = declaration ? &lib.Declarations[*declaration] : nullptr;
        const std::string_view kind = d ? std::string_view{d->Node} : std::string_view{std::get<std::string>(node.Op)};
        for (const auto &input : node.Inputs) {
            if (const auto *image = std::get_if<ops::Image>(&input.Source)) {
                const bool image_alpha = d && kind == "image" ? mx::Words(d->Outputs.front().Type) == 4u && (any & Alpha) : true;
                alpha[image->Slot] = alpha[image->Slot] || image_alpha;
                continue;
            }
            const auto *link = std::get_if<ops::Link>(&input.Source);
            if (!link) continue;
            const bool same_type = d && std::ranges::any_of(d->Inputs, [&](const mx::Port &port) { return port.Name == input.Name && port.Type == d->Outputs.front().Type; });
            const bool selects = kind == "ifequal" || kind == "ifgreater" || kind == "ifgreatereq";
            uint32_t components = All;
            // A passthrough passes its input, and a conversion keeps each component of its own it takes and spreads a single one.
            if (kind == "dot") components = any;
            else if (const auto type = d ? std::optional{d->Outputs.front().Type} : node.Output; kind == "convert" && type) components = (any & ((1u << mx::Words(*type)) - 1u)) | 1u;
            else if (kind.starts_with("separate")) {
                components = 0u;
                for (uint32_t o = 0; o < outputs.size(); ++o) components |= outputs[o] ? 1u << o : 0u;
            } else if (kind == "extract" && input.Name == "in") {
                const auto index = std::ranges::find(node.Inputs, std::string_view{"index"}, &ops::Input::Name);
                const auto *literal = index != node.Inputs.end() ? std::get_if<ops::Literal>(&index->Source) : nullptr;
                const auto *words = literal ? std::get_if<std::vector<uint32_t>>(&literal->Value) : nullptr;
                if (words && !words->empty()) components = 1u << std::min((*words)[0], 31u);
            } else if (same_type && (selects ? input.Name == "in1" || input.Name == "in2" : std::ranges::contains(ComponentwiseNodes, kind))) {
                components = any;
            }
            take(*link, components);
        }
    }
    return alpha;
}

// The alpha the graph's output computes as one channel of a read of UDIM tiles, times a scale plus a bias, in the form a UDIM file's import gives it, or none for any other form.
// Each tile's slot is its image's slot of the graph's image table.
std::optional<std::pair<PatternAlpha, std::vector<PatternAlphaTile>>> TiledAlphaOf(const ops::Graph &graph, std::span<const OpImage> images, ops::Link output) {
    const auto &lib = mx::Libraries();
    // The node of a link, where its declaration is `name` and it reads output zero.
    const auto node = [&](const ops::Link &link, std::string_view name) -> const ops::Node * {
        const auto &n = graph.Nodes[link.Node];
        const auto *declaration = std::get_if<uint32_t>(&n.Op);
        return declaration && lib.Declarations[*declaration].Name == name && link.Output == 0u ? &n : nullptr;
    };
    const auto input = [](const ops::Node &n, std::string_view name) -> const ops::Source * {
        const auto found = std::ranges::find(n.Inputs, name, &ops::Input::Name);
        return found == n.Inputs.end() ? nullptr : &found->Source;
    };
    const auto link = [&](const ops::Node &n, std::string_view name) {
        const auto *source = input(n, name);
        return source ? std::get_if<ops::Link>(source) : nullptr;
    };
    const auto word = [&](const ops::Node &n, std::string_view name) -> std::optional<uint32_t> {
        const auto *source = input(n, name);
        const auto *w = source ? std::get_if<ops::Word>(source) : nullptr;
        return w ? std::optional{w->Offset} : std::nullopt;
    };
    const auto text = [&](const ops::Node &n, std::string_view name) {
        const auto *source = input(n, name);
        const auto *literal = source ? std::get_if<ops::Literal>(source) : nullptr;
        const auto *value = literal ? std::get_if<std::string>(&literal->Value) : nullptr;
        return value ? std::string_view{*value} : std::string_view{};
    };
    const auto &separate = graph.Nodes[output.Node];
    const auto *separate_declaration = std::get_if<uint32_t>(&separate.Op);
    if (!separate_declaration || lib.Declarations[*separate_declaration].Name != "ND_separate4_color4") return {};
    const auto channel = output.Output;
    const auto *at = link(separate, "in");
    PatternAlpha alpha{.Scale = InvalidOffset, .Bias = InvalidOffset, .Channel = channel};
    if (const auto *add = at ? node(*at, "ND_add_color4") : nullptr; add && word(*add, "in2")) {
        alpha.Bias = *word(*add, "in2") + channel;
        at = link(*add, "in1");
    }
    if (const auto *multiply = at ? node(*at, "ND_multiply_color4") : nullptr; multiply && word(*multiply, "in2")) {
        alpha.Scale = *word(*multiply, "in2") + channel;
        at = link(*multiply, "in1");
    }
    // The chain of tile tests, each of the same tile number and coordinates, which ends at the fallback.
    std::vector<PatternAlphaTile> tiles;
    const ops::Link *number = nullptr, *local = nullptr;
    while (at) {
        const auto *test = node(*at, "ND_ifequal_color4");
        if (!test) return {};
        const auto *value = link(*test, "value1"), *read = link(*test, "in1");
        const auto *image = read ? node(*read, "ND_image_color4") : nullptr;
        const auto *file = image ? input(*image, "file") : nullptr;
        const auto *slot = file ? std::get_if<ops::Image>(file) : nullptr;
        const auto *texcoord = image ? link(*image, "texcoord") : nullptr;
        if (!value || !slot || !texcoord || !word(*test, "value2") || !word(*image, "default") || (number && *number != *value) || (local && *local != *texcoord)) return {};
        number = value;
        local = texcoord;
        const auto wrap = [](std::string_view mode) { return mode == "periodic" ? TextureWrap::Repeat : mode == "mirror" ? TextureWrap::MirroredRepeat :
                                                                                                                           TextureWrap::ClampToEdge; };
        const auto filter = text(*image, "filtertype") == "closest" ? TextureFilter::Nearest : TextureFilter::Linear;
        const TextureSampling sampling{wrap(text(*image, "uaddressmode")), wrap(text(*image, "vaddressmode")), filter, filter, MipFilter::None, images[slot->Slot].Read.Srgb};
        tiles.push_back({*word(*test, "value2"), slot->Slot, PackSampling(sampling), *word(*image, "default") + channel});
        if (const auto fallback = word(*test, "in2")) {
            alpha.Fallback = *fallback + channel;
            at = nullptr;
        } else {
            at = link(*test, "in2");
            if (!at) return {};
        }
    }
    if (tiles.empty()) return {};
    // The tile number: the integer parts of two components of the coordinates, the second times the columns, plus the first tile's number.
    const auto *first = node(*number, "ND_add_float");
    const auto *sum = first ? link(*first, "in1") : nullptr;
    const auto *row = sum ? node(*sum, "ND_add_float") : nullptr;
    const auto *u_part = row ? link(*row, "in1") : nullptr, *v_scaled = row ? link(*row, "in2") : nullptr;
    const auto *columns = v_scaled ? node(*v_scaled, "ND_multiply_float") : nullptr;
    const auto *v_part = columns ? link(*columns, "in1") : nullptr;
    if (!first || !word(*first, "in2") || !u_part || !columns || !word(*columns, "in2") || !v_part) return {};
    // The fractional parts: the coordinates less the integer parts.
    const auto *difference = node(*local, "ND_subtract_vector2");
    const auto *whole = difference ? link(*difference, "in2") : nullptr;
    const auto *combine = whole ? node(*whole, "ND_combine2_vector2") : nullptr;
    const auto *coordinates = difference ? link(*difference, "in1") : nullptr;
    if (!combine || !coordinates || !link(*combine, "in1") || *link(*combine, "in1") != *u_part || !link(*combine, "in2") || *link(*combine, "in2") != *v_part) return {};
    // Each integer part is the floor of a component of the same coordinates, a texture coordinate set.
    const auto component = [&](const ops::Link &part) -> std::optional<uint32_t> {
        const auto *floor = node(part, "ND_floor_float");
        const auto *in = floor ? link(*floor, "in") : nullptr;
        const auto *extract = in ? node(*in, "ND_extract_vector2") : nullptr;
        const auto *from = extract ? link(*extract, "in") : nullptr;
        return from && *from == *coordinates ? word(*extract, "index") : std::nullopt;
    };
    const auto *set = node(*coordinates, "ND_texcoord_vector2");
    const auto u = component(*u_part), v = component(*v_part);
    if (!set || !word(*set, "index") || !u || !v) return {};
    alpha.Set = *word(*set, "index");
    alpha.U = *u;
    alpha.V = *v;
    alpha.Columns = *word(*columns, "in2");
    alpha.First = *word(*first, "in2");
    alpha.Tiles = uint32_t(tiles.size());
    return std::pair{alpha, std::move(tiles)};
}

// A material's linked Surface inputs compiled into one program, which links with the other materials' before the material keeps it.
struct CompiledMaterial {
    state::Entity Material;
    CookPlan Plan;
    OpGraph Graph;
    std::vector<uint16_t> Sockets;
    const ops::Compiled *Compiled;
};
// The settle pass writes a material's layout, faults and program directly, outside an action's Apply, as the cook does for a geometry graph, since the graph derives them.
// Lays out the material's value block and compiles its linked Surface inputs, or drops its nodes' faults and removes its program where it links none.
std::optional<CompiledMaterial> CompileMaterial(state::Registry &r, state::Entity material) {
    auto [plan, layout, surface, outputs, sockets] = LinksOf(r, material);
    LayoutOpValues(r, material, plan, layout);
    if (outputs.empty()) {
        for (uint32_t n = 0; n < plan.Nodes.size(); ++n) Drop<NodeError>(r, PathOf(plan, n));
        r.remove<MaterialProgram>(material);
        return {};
    }
    auto graph = SurfaceGraph(r, plan, layout, outputs, sockets, surface);
    const auto &compiled = ops::CompileShared(ops::GetDrivers(r), graph.Graph, ops::Domain::Surface);
    return CompiledMaterial{material, std::move(plan), std::move(graph), std::move(sockets), &compiled};
}
// Keeps the linked program on the material, or its faults on the material's nodes, and drops the fault of each other node.
void KeepProgram(state::Registry &r, const CompiledMaterial &m) {
    const auto &program = m.Compiled->Program;
    std::vector<bool> faulted(m.Plan.Nodes.size());
    MaterialProgram kept{.Base = m.Graph.Base};
    if (!program) {
        for (const auto &fault : program.error()) faulted[m.Graph.Nodes[fault.Node]] = true;
        KeepFaults(r, m.Plan, m.Graph, program.error());
    } else {
        kept.Program = *m.Compiled->Index;
        kept.Needs = program->Needs;
        for (const auto s : m.Sockets) kept.Inputs |= 1u << s;
        for (const auto type : program->Outputs) kept.Words += mx::Words(type);
        const auto alpha = ReadsImageAlpha(m.Graph.Graph, m.Graph.Images.size());
        for (uint32_t i = 0; i < m.Graph.Images.size(); ++i) {
            kept.Images.push_back(m.Graph.Images[i].Read);
            if (alpha[i] && m.Graph.Images[i].Read.ImageEntity != state::Null) kept.AlphaImages.push_back(m.Graph.Images[i].Read.ImageEntity);
        }
        kept.Attributes = program->Attributes;
        if (const auto alpha = std::ranges::find(m.Sockets, uint16_t(PbrInput::Alpha)); alpha != m.Sockets.end()) {
            kept.Alpha = TiledAlphaOf(m.Graph.Graph, m.Graph.Images, m.Graph.Graph.Outputs[alpha - m.Sockets.begin()]);
        }
    }
    for (uint32_t n = 0; n < m.Plan.Nodes.size(); ++n) {
        if (!faulted[n]) Drop<NodeError>(r, PathOf(m.Plan, n));
    }
    r.emplace_or_replace<MaterialProgram>(m.Material, std::move(kept));
}
// Compiles the materials' graphs, links their programs in one batch, and keeps each program or its faults.
void CompileMaterials(state::Registry &r, std::span<const state::Entity> materials) {
    std::vector<CompiledMaterial> compiled;
    for (const auto material : materials)
        if (auto program = CompileMaterial(r, material)) compiled.push_back(std::move(*program));
    if (!compiled.empty()) ops::LinkCompiled(r, ops::GetDrivers(r));
    for (const auto &program : compiled) KeepProgram(r, program);
}

// Appends the pattern's image table of the image reads, and its attribute directory where its program reads named attributes, to the words, at the word offsets the pattern takes.
// The directory holds the count of mesh records, the word of a table holding no attribute, then each record's table word, which is InvalidOffset for a record `drawn` lacks.
// The images are those of `materials`, the registry holding the material, and the records those of `meshes`, the store of the registry that draws it.
void AppendTables(const state::Registry &materials, const MeshStore &meshes, std::vector<uint32_t> &words, MaterialPattern &pattern, std::span<const ImageRead> images, std::span<const ops::Attribute> attributes, std::span<const uint32_t> drawn) {
    pattern.Program.Images.Offset = uint32_t(words.size());
    for (const auto &image : images) words.append_range(std::bit_cast<std::array<uint32_t, 2>>(DocumentImage(materials, image).Texture));
    if (attributes.empty()) return;
    const auto append = [&](std::span<const OpAttributeRef> table) {
        const auto at = uint32_t(words.size());
        words.append_range(std::span{reinterpret_cast<const uint32_t *>(table.data()), table.size() * sizeof(OpAttributeRef) / sizeof(uint32_t)});
        return at;
    };
    pattern.Program.Attributes.Offset = uint32_t(words.size());
    const uint32_t ids = drawn.empty() ? 0u : drawn.back() + 1u;
    words.push_back(ids);
    words.push_back(0u);
    words.resize(words.size() + ids, InvalidOffset);
    words[pattern.Program.Attributes.Offset + 1u] = append(std::vector<OpAttributeRef>(attributes.size()));
    for (const auto id : drawn) words[pattern.Program.Attributes.Offset + 2u + id] = append(MaterialAttributes(meshes, id, ops::Domain::Surface, attributes));
}

// Writes the pattern of each material by record index, then each pattern's image table and attribute directory, into a new records buffer, or releases it where no material computes inputs.
// Records that hold what the buffer holds leave it as it is.
// The materials and their programs are those of the registry whose shading `r` draws with, and the mesh records the patterns resolve named attributes on are its own.
// Returns whether the records changed.
bool WritePatterns(state::Registry &r) {
    auto &patterns = r.Resources.get<MaterialPatterns>();
    auto &buffers = r.Resources.get<GpuBuffers>();
    const auto &m = ShadingRegistry(r);
    const auto value_slot = m.Resources.get<const GpuBuffers>().OpValues.Buffer.Slot;
    const auto programs = m.view<const MaterialProgram, const Material>();
    const auto &value = r.Resources.get<const MaterialGraphChanges>().Value;
    // Records that are held stay without a program, since a frame that shades with the features of its last one reads them.
    if (!patterns.Records && !value && std::ranges::none_of(programs, [&](state::Entity e) { return m.get<const MaterialProgram>(e).Program.has_value(); })) return false;
    const auto count = r.Resources.get<const MaterialRecords>().Count<PBRMaterial>();
    patterns.Count = count;
    patterns.Values.clear();
    patterns.Words = 0u;
    // A pattern reading named attributes reads, for the mesh drawing it, the attribute table resolved on that mesh's record, which each drawn record holds.
    std::vector<uint32_t> drawn;
    if ((value && !value->Program.Attributes.empty()) || std::ranges::any_of(programs, [&](state::Entity e) { return !m.get<const MaterialProgram>(e).Attributes.empty(); })) {
        for (const auto e : r.view<const EvaluatedMesh>())
            if (const auto id = DrawnStoreId(r, e)) drawn.push_back(*id);
        for (const auto e : r.view<const MeshHandle>())
            if (const auto id = DrawnStoreId(r, e)) drawn.push_back(*id);
        SortUnique(drawn);
    }
    std::vector<MaterialPattern> records(count);
    std::vector<uint32_t> words(count * sizeof(MaterialPattern) / sizeof(uint32_t)); // The records, then their tables
    const auto write = [&](state::Entity material, const MaterialProgram &program, uint32_t index) {
        const auto *block = m.try_get<const OpValueBlock>(material);
        auto &pattern = records[index] = {
            .Program = {.Index = *program.Program, .Needs = program.Needs, .Values = {value_slot, (block ? block->Block.Offset : 0u) + program.Base}},
            .Inputs = program.Inputs,
            .Words = program.Words,
        };
        AppendTables(m, r.Resources.get<const MeshStore>(), words, pattern, program.Images, program.Attributes, drawn);
        // A computed alpha a ray reads as data follows, with each tile at its image's texture slot, or at none without a texture.
        if (program.Alpha) {
            const auto &[alpha, tiles] = *program.Alpha;
            pattern.Alpha = uint32_t(words.size());
            words.append_range(std::bit_cast<std::array<uint32_t, sizeof(PatternAlpha) / sizeof(uint32_t)>>(alpha));
            for (auto tile : tiles) {
                const auto &read = program.Images[tile.Slot];
                tile.Slot = DocumentImage(m, read).Texture.Texture ? m.get<const Image>(read.ImageEntity).Slot : InvalidSlot;
                words.append_range(std::bit_cast<std::array<uint32_t, sizeof(PatternAlphaTile) / sizeof(uint32_t)>>(tile));
            }
        }
        if (block) patterns.Values.push_back(block->Block);
        patterns.Words = std::max(patterns.Words, program.Words);
    };
    for (const auto [material, program, record] : programs.each()) {
        if (program.Program && record.Index < count) write(material, program, record.Index);
    }
    if (value) write(value->Material, value->Program, 0u);
    std::memcpy(words.data(), records.data(), count * sizeof(MaterialPattern));
    // Each record's image table and attribute directory are in the records buffer.
    const auto set_slots = [&](std::span<MaterialPattern> records, uint32_t slot) {
        for (auto &pattern : records) {
            pattern.Program.Images.Slot = slot;
            if (pattern.Program.Attributes.Offset) pattern.Program.Attributes.Slot = slot;
        }
    };
    if (patterns.Records) {
        set_slots({reinterpret_cast<MaterialPattern *>(words.data()), count}, patterns.Records->Slot);
        if (std::ranges::equal(std::as_bytes(std::span{words}), patterns.Records->Contents().first(patterns.Records->UsedSize))) return false;
    }
    patterns.Records = std::make_unique<mtl::Buffer>(buffers.Ctx, std::as_bytes(std::span{words}));
    set_slots(patterns.Records->GetMutableSpan<MaterialPattern>({0u, count}), patterns.Records->Slot);
    return true;
}
// The text of an image node in a MaterialX document: its source file's path, or its name for an image without one.
std::string ImageFile(const state::Registry &r, state::Entity entity) {
    const auto *image = r.valid(entity) ? r.try_get<const Image>(entity) : nullptr;
    if (!image) return {};
    const auto *path = std::get_if<std::string>(&image->Source);
    return path ? project::ResolveAsset(r, *path).string() : image->Name;
}

// The value of a word input of plan node `n`'s op: the constant of the port the input reads, or else the node's literal, or none for an input the op leaves out.
std::optional<std::vector<uint32_t>> WordValue(const state::Registry &r, const CookPlan &plan, uint32_t n, std::string_view input, mx::Type type) {
    const auto &authored = Authored(r, plan.Nodes[n]);
    const auto &op = authored.get<const Op>(plan.Nodes[n].Entity);
    const auto socket = InputSocket(*DefinitionOf(op.Node), input);
    const auto *constant = socket ? &plan.Inputs[plan.InputFirst[n] + *socket].Constant : nullptr;
    if (constant && *constant) return std::vector<uint32_t>{(*constant)->Words.begin(), (*constant)->Words.begin() + mx::Words(type)};
    if (!op.Literals.contains(input)) return {};
    return std::vector<uint32_t>{std::from_range, LiteralWords(authored, plan.Nodes[n].Entity, input, type)};
}

// Whether every texture coordinate node of the graph reads the first set, whose coordinates a texel of the unit square holds.
bool ReadsFirstTexcoords(const state::Registry &r, const CookPlan &plan, const OpGraph &graph) {
    const auto &lib = mx::Libraries();
    for (uint32_t i = 0; i < graph.Graph.Nodes.size(); ++i) {
        const auto &node = graph.Graph.Nodes[i];
        const auto *declaration = std::get_if<uint32_t>(&node.Op);
        if ((declaration ? std::string_view{lib.Declarations[*declaration].Node} : std::string_view{std::get<std::string>(node.Op)}) != "texcoord") continue;
        const auto index = std::ranges::find(node.Inputs, "index", &ops::Input::Name);
        if (index == node.Inputs.end()) continue;
        const auto *word = std::get_if<ops::Word>(&index->Source);
        if (!word) return false;
        // An index the op leaves out reads the first set.
        const auto value = WordValue(r, plan, graph.Nodes[i], "index", word->Type);
        if (value && (value->empty() || value->front() != 0u)) return false;
    }
    return true;
}
} // namespace

std::string_view SurfaceInputName(PbrInput input, bool open_pbr) { return open_pbr ? OpenPbrInputNames[uint32_t(input)] : detail::SurfaceSockets[uint32_t(input)].Name; }

std::expected<mx::MaterialDocument, std::string> MaterialXOf(const state::Registry &r, state::Entity material, const PBRMaterial &record, MaterialXAuthoring *authoring) {
    const auto &lib = mx::Libraries();
    // MaterialX names hold letters, digits and underscores, and begin with a letter or underscore as USD names do.
    const auto name = usd::PrimName(r.get<const Material>(material).Name);
    // A material without a graph computes none of its inputs.
    const auto links = r.all_of<MaterialGraph>(material) ? LinksOf(r, material) : SurfaceLinks{.Surface = NoNode};
    const auto &plan = links.Plan;
    const auto graph = OpGraphOf(r, plan, links.Layout, links.Outputs, FiltersOf(r, plan));
    mx::MaterialDocument document{.Name = name, .Graph = {.Name = "NG_" + name}};
    auto &nodes = document.Graph.Nodes;
    const auto output_type = [&](const mx::NodeOutput &from) { return lib.Declarations[nodes[from.Node].Declaration].Outputs[from.Output].Type; };
    // A value of another type reads through a convert node.
    const auto converted = [&](mx::Source source, mx::Type from, mx::Type to, std::string node_name) -> mx::Source {
        if (from == to) return source;
        nodes.push_back({.Name = std::move(node_name), .Declaration = *mx::FindDeclaration(lib, "convert", std::array{mx::TypedInput{"in", from}}, to), .Inputs = {{0u, std::move(source)}}});
        return mx::NodeOutput{uint32_t(nodes.size() - 1u), 0u};
    };
    std::vector<uint32_t> index(graph.Graph.Nodes.size());
    for (uint32_t i = 0; i < graph.Graph.Nodes.size(); ++i) {
        const auto &node = graph.Graph.Nodes[i];
        const auto n = graph.Nodes[i];
        const auto &authored = Authored(r, plan.Nodes[n]);
        const auto &op = authored.get<const Op>(plan.Nodes[n].Entity);
        // Each input's value or link, and its type.
        std::vector<std::tuple<std::string, mx::Source, mx::Type>> sources;
        for (const auto &input : node.Inputs) {
            if (const auto *link = std::get_if<ops::Link>(&input.Source)) {
                const mx::NodeOutput from{index[link->Node], link->Output};
                sources.emplace_back(input.Name, from, output_type(from));
            } else if (const auto *image = std::get_if<ops::Image>(&input.Source)) {
                sources.emplace_back(input.Name, mx::Value{ImageFile(r, graph.Images[image->Slot].Read.ImageEntity)}, mx::Type::Filename);
            } else if (const auto *word = std::get_if<ops::Word>(&input.Source)) {
                // A field read's default and an input the op leaves out take the declaration's default.
                const auto value = std::ranges::contains(graph.Reads, i, &OpRead::Node) ? std::nullopt : WordValue(r, plan, n, input.Name, word->Type);
                if (value) sources.emplace_back(input.Name, mx::Value{*value}, word->Type);
            } else {
                const auto &literal = std::get<ops::Literal>(input.Source);
                sources.emplace_back(input.Name, literal.Value, literal.Type);
            }
        }
        // A node the graph names by its MaterialX node resolves from its inputs' types.
        const auto declaration = [&]() -> std::optional<uint32_t> {
            if (const auto *resolved = std::get_if<uint32_t>(&node.Op)) return *resolved;
            const auto typed = sources | std::views::transform([](const auto &source) { return mx::TypedInput{std::get<0>(source), std::get<2>(source)}; }) | std::ranges::to<std::vector>();
            const auto resolution = ops::Resolve(lib, std::get<std::string>(node.Op), typed, node.Output);
            return resolution ? std::optional{resolution->Declaration} : std::nullopt;
        }();
        if (!declaration) return std::unexpected{std::format("Node '{}' of material '{}' has no MaterialX declaration for its inputs", op.Node, name)};
        const auto &d = lib.Declarations[*declaration];
        mx::GraphNode written{.Name = std::format("{}{}", d.Node, i), .Declaration = *declaration};
        for (auto &[input, source, type] : sources) {
            const auto port = PortOf(d, input);
            const auto to = d.Inputs[port].Type;
            const bool value = to == mx::Type::String || to == mx::Type::Filename;
            written.Inputs.push_back({port, value ? std::move(source) : converted(std::move(source), type, to, std::format("convert{}_{}", i, input))});
        }
        // An image input decodes its image as its read does.
        for (const auto &input : node.Inputs) {
            const auto *image = std::get_if<ops::Image>(&input.Source);
            if (image && graph.Images[image->Slot].Read.Srgb) std::ranges::find(written.Inputs, PortOf(d, input.Name), &mx::GraphInput::Input)->ColorSpace = mx::SrgbTexture;
        }
        index[i] = uint32_t(nodes.size());
        if (authoring) {
            if (const auto *kept = authored.try_get<const usd::KeptPrims>(plan.Nodes[n].Entity)) {
                if (const auto shader = kept->Prims.find(""); shader != kept->Prims.end()) authoring->ShaderMetadata.emplace(index[i], &shader->second);
            }
        }
        nodes.push_back(std::move(written));
    }
    const auto graph_output = [&](std::string_view name, mx::Type type, mx::Source source) {
        document.Outputs.emplace_back(std::string{name}, type);
        document.Graph.Outputs.push_back(std::move(source));
        return uint32_t(document.Graph.Outputs.size() - 1u);
    };
    std::vector<std::optional<uint32_t>> computed(std::size(detail::SurfaceSockets));
    for (size_t o = 0; o < links.Sockets.size(); ++o) {
        const auto socket = links.Sockets[o];
        const auto &from = graph.Graph.Outputs[o];
        const mx::NodeOutput output{index[from.Node], from.Output};
        const std::string input{detail::SurfaceSockets[socket].Name};
        const auto type = SurfaceInputType(socket);
        computed[socket] = graph_output(input, type, converted(output, output_type(output), type, "convert_" + input));
    }
    const auto words = [](auto... values) { return mx::Value{std::vector<uint32_t>{std::bit_cast<uint32_t>(values)...}}; };
    const auto color = [&](vec3 c) { return words(c.x, c.y, c.z); };
    // A node of the named MaterialX node over the typed sources, resolved from their types.
    const auto node = [&](std::string_view op, std::vector<std::tuple<std::string_view, mx::Source, mx::Type>> inputs) -> mx::NodeOutput {
        const auto typed = inputs | std::views::transform([](const auto &input) { return mx::TypedInput{std::get<0>(input), std::get<2>(input)}; }) | std::ranges::to<std::vector>();
        const auto declaration = ops::Resolve(lib, op, typed)->Declaration;
        mx::GraphNode written{.Name = std::format("{}_{}", op, nodes.size()), .Declaration = declaration};
        for (auto &[input, source, _] : inputs) written.Inputs.push_back({PortOf(lib.Declarations[declaration], input), std::move(source)});
        nodes.push_back(std::move(written));
        return {uint32_t(nodes.size() - 1u), 0u};
    };
    // The record's fields that a channel of the material's animations keys.
    std::vector<ChannelTarget> keyed;
    if (const auto *clips = r.try_get<const AnimationClips>(material)) {
        for (const auto &clip : clips->Clips) {
            for (const auto &channel : clip.Channels) {
                if (channel.Target.Component == animation::StoreOf<PBRMaterial>()) keyed.push_back(channel.Target);
            }
        }
    }
    std::map<const TextureInfo *, mx::NodeOutput> channel_samples;
    // The texture's sample as the material takes it, as the type or as the channel of its texels, with the address modes of its read.
    const auto sample = [&](const TextureInfo &texture, mx::Type type, std::optional<uint32_t> channel = {}, std::optional<mx::NodeOutput> *rotation = nullptr) -> mx::Source {
        const auto extract = [&](mx::NodeOutput from) { return node("extract", {{"in", from, mx::Type::Color4}, {"index", words(*channel), mx::Type::Integer}}); };
        if (channel) {
            if (const auto sample = channel_samples.find(&texture); sample != channel_samples.end()) return extract(sample->second);
        }
        const auto entity = ImageAt(r, texture.Slot);
        const auto targets = animation::TextureTransformTargets(record, texture);
        const bool transform_keyed = std::ranges::any_of(keyed, [&](const ChannelTarget &target) {
            return targets.front().Offset <= target.Offset && target.Offset <= targets.back().Offset;
        });
        std::array<uint32_t, 3> transform_nodes{};
        const auto graph = ops::TextureGraph(lib, texture, channel ? mx::Type::Color4 : type, {}, transform_keyed, &transform_nodes);
        const auto first = uint32_t(nodes.size());
        if (rotation && (texture.UvRotation != 0.f || std::ranges::contains(keyed, targets.back()))) *rotation = mx::NodeOutput{first + transform_nodes.back(), 0u};
        for (const auto &graph_node : graph.Nodes) {
            const auto declaration = std::get<uint32_t>(graph_node.Op);
            const auto &d = lib.Declarations[declaration];
            mx::GraphNode written{.Name = std::format("{}_{}", d.Node, nodes.size()), .Declaration = declaration};
            for (const auto &input : graph_node.Inputs) {
                const bool srgb = std::holds_alternative<ops::Image>(input.Source) && (texture.Sampling & SamplingSrgb) != 0u;
                written.Inputs.push_back({PortOf(d, input.Name), std::visit(overloaded{
                                                                                [&](const ops::Literal &l) -> mx::Source { return l.Value; },
                                                                                [&](const ops::Link &l) -> mx::Source { return mx::NodeOutput{first + l.Node, l.Output}; },
                                                                                [&](const ops::Image &) -> mx::Source { return mx::Value{ImageFile(r, entity)}; },
                                                                                [&](const ops::Word &) -> mx::Source { std::unreachable(); },
                                                                            },
                                                                            input.Source),
                                          std::string{srgb ? mx::SrgbTexture : std::string_view{}}});
            }
            // An image whose filtertype reads with other filters than the texture's sets its filter extension inputs.
            if (d.Node == "image") {
                const auto filtertype = std::ranges::find(written.Inputs, PortOf(d, "filtertype"), &mx::GraphInput::Input);
                const auto s = UnpackSampling(texture.Sampling);
                if (ops::FiltertypeFilters(filtertype == written.Inputs.end() ? "linear" : std::get<std::string>(std::get<mx::Value>(filtertype->Source))) != std::tuple{s.MagFilter, s.MinFilter, s.Mip}) {
                    for (const auto name : {ops::TextureFilterNames[uint32_t(s.MagFilter)], ops::TextureFilterNames[uint32_t(s.MinFilter)], ops::MipFilterNames[uint32_t(s.Mip)]}) {
                        written.Extensions.push_back({uint32_t(written.Extensions.size()), mx::Value{std::string{name}}});
                    }
                }
            }
            nodes.push_back(std::move(written));
        }
        if (authoring && transform_keyed) {
            for (uint32_t i = 0; i < targets.size(); ++i) {
                const auto target = std::ranges::find(keyed, targets[i]);
                if (target == keyed.end()) continue;
                const auto n = first + transform_nodes[i];
                const auto &d = lib.Declarations[nodes[n].Declaration];
                authoring->Channels.push_back({n, uint32_t(PortOf(d, i == 2u ? "in1" : "in2")), *target});
            }
        }
        const mx::NodeOutput output{first + graph.Outputs[0].Node, graph.Outputs[0].Output};
        if (!channel) return output;
        channel_samples.emplace(&texture, output);
        return extract(output);
    };
    const auto scalar = [&](const TextureChannel &texture) { return sample(texture.Texture, mx::Type::Float, uint32_t(texture.Channel)); };
    const auto times = [&](mx::Source source, mx::Type type, mx::Value factor) -> mx::Source { return node("multiply", {{"in1", std::move(source), type}, {"in2", std::move(factor), type}}); };
    // A normal texture's normal in the tangent frame, mapped to [-1, 1] and scaled along each axis of the tangent plane.
    const auto normal = [&](const TextureInfo &texture, vec2 scale) -> mx::Source {
        std::optional<mx::NodeOutput> rotation;
        const auto read = sample(texture, mx::Type::Vector3, {}, &rotation);
        const auto unit = node("subtract", {{"in1", node("multiply", {{"in1", read, mx::Type::Vector3}, {"in2", words(2.f), mx::Type::Float}}), mx::Type::Vector3}, {"in2", words(1.f), mx::Type::Float}});
        auto scaled = times(unit, mx::Type::Vector3, words(scale.x, scale.y, 1.f));
        if (rotation) scaled = node("rotate3d", {{"in", std::move(scaled), mx::Type::Vector3}, {"amount", *rotation, mx::Type::Float}, {"axis", words(0.f, 0.f, 1.f), mx::Type::Vector3}});
        return scaled;
    };
    // Each shader input a Surface input computes reads its graph output, one a texture of the material scales reads the scaled sample through a graph output, and the material's values give the others.
    const auto input = [&](std::string_view name, mx::Type type, mx::Value value) {
        if (!std::holds_alternative<std::string>(value) || !std::get<std::string>(value).empty()) document.Surface.push_back({.Name = std::string{name}, .Type = type, .Source = std::move(value)});
    };
    // Encode a signed tangent normal for the standard MaterialX normalmap input.
    const auto normalmap = [&](std::string_view name, mx::Source tangent) -> mx::NodeOutput {
        const auto scaled = node("multiply", {{"in1", std::move(tangent), mx::Type::Vector3}, {"in2", words(0.5f), mx::Type::Float}});
        const auto encoded = node("add", {{"in1", scaled, mx::Type::Vector3}, {"in2", words(0.5f), mx::Type::Float}});
        const auto declaration = *mx::FindDeclaration(lib, "normalmap", std::array{mx::TypedInput{"in", mx::Type::Vector3}, mx::TypedInput{"scale", mx::Type::Float}}, mx::Type::Vector3);
        nodes[scaled.Node].Name = std::format("{}_scaled", name);
        nodes[encoded.Node].Name = std::format("{}_encoded", name);
        nodes.push_back({.Name = std::format("{}_map", name), .Declaration = declaration, .Inputs = {{PortOf(lib.Declarations[declaration], "in"), encoded}}});
        return {uint32_t(nodes.size() - 1u), 0u};
    };
    const auto output = [&](std::string_view name, mx::Type type, mx::Source source, bool tangent_normal = false) {
        if (tangent_normal) source = normalmap(name, std::move(source));
        document.Surface.push_back({.Name = std::string{name}, .Type = type, .Source = graph_output(name, type, std::move(source))});
    };
    const auto textured = [](const TextureInfo &texture) { return texture.Slot != InvalidSlot; };
    // An OpenPbr record writes open_pbr_surface, whose inputs hold the values of its fields, and each Surface input it computes under the open_pbr_surface name of the same meaning.
    // An unlit record writes surface_unlit, whose emission color is the base color and whose opacity is the alpha.
    const bool unlit = record.Unlit != 0u, open_pbr = !unlit && record.Model == SurfaceModel::OpenPbr;
    if (unlit) document.Shader = "ND_surface_unlit";
    else if (open_pbr) document.Shader = "ND_open_pbr_surface_surfaceshader";
    const auto shader_input = [&](uint32_t s) -> std::string_view {
        if (unlit && s == uint32_t(PbrInput::BaseColor)) return "emission_color";
        if (unlit) return s == uint32_t(PbrInput::Alpha) ? "opacity" : "";
        return SurfaceInputName(PbrInput(s), open_pbr);
    };
    const auto surface = [&](PbrInput pbr, mx::Value value, const TextureInfo *texture, auto &&textured_value) {
        const auto s = uint32_t(pbr);
        const auto type = SurfaceInputType(s);
        const auto name = shader_input(s);
        if (name.empty()) return;
        if (computed[s]) {
            const auto index = *computed[s];
            if (type == mx::Type::Vector3) document.Graph.Outputs[index] = normalmap(document.Outputs[index].first, std::move(document.Graph.Outputs[index]));
            document.Surface.push_back({.Name = std::string{name}, .Type = type, .Source = index});
        } else if (texture && textured(*texture)) output(name, type, textured_value(), type == mx::Type::Vector3);
        else input(name, type, std::move(value));
    };
    // A float input that the scalar texture scales.
    const auto scaled = [&](PbrInput pbr, float factor, const TextureChannel &texture) {
        surface(pbr, words(factor), &texture.Texture, [&] { return times(scalar(texture), mx::Type::Float, words(factor)); });
    };
    // A color input that the color texture scales.
    const auto tinted = [&](PbrInput pbr, vec3 factor, const TextureInfo &texture) {
        surface(pbr, color(factor), &texture, [&] { return times(sample(texture, mx::Type::Color3), mx::Type::Color3, color(factor)); });
    };
    const auto extension = [&](std::string_view name, mx::Type type, mx::Value value, bool at_default, const TextureInfo *texture, auto &&textured_value) {
        if (texture && textured(*texture)) {
            document.Extensions.push_back({.Name = std::string{name}, .Type = type, .Source = graph_output(name, type, textured_value())});
        } else if (!at_default) {
            document.Extensions.push_back({.Name = std::string{name}, .Type = type, .Source = std::move(value)});
        }
    };
    tinted(PbrInput::BaseColor, vec3{record.BaseColorFactor}, record.BaseColorTexture);
    if (unlit) {
        const bool opaque = record.AlphaMode == MaterialAlphaMode::Opaque;
        const auto alpha = [&] { return times(scalar(record.OpacityTexture), mx::Type::Float, words(record.BaseColorFactor.w)); };
        if (opaque) {
            extension("alpha", mx::Type::Float, words(record.BaseColorFactor.w), record.BaseColorFactor.w == 1.f, &record.OpacityTexture.Texture, alpha);
        } else {
            surface(PbrInput::Alpha, words(record.BaseColorFactor.w), &record.OpacityTexture.Texture, alpha);
            extension("alpha_mode", mx::Type::Integer, words(uint32_t(record.AlphaMode)), false, nullptr, [] { return mx::Source{}; });
        }
        const PBRMaterial defaults;
        extension("alpha_cutoff", mx::Type::Float, words(record.AlphaCutoff), record.AlphaMode != MaterialAlphaMode::Mask && record.AlphaCutoff == defaults.AlphaCutoff, nullptr, [] { return mx::Source{}; });
        extension("metallic", mx::Type::Float, words(record.MetallicFactor), record.MetallicFactor == defaults.MetallicFactor, &record.MetallicTexture.Texture, [&] { return times(scalar(record.MetallicTexture), mx::Type::Float, words(record.MetallicFactor)); });
        extension("roughness", mx::Type::Float, words(record.RoughnessFactor), record.RoughnessFactor == defaults.RoughnessFactor, &record.RoughnessTexture.Texture, [&] { return times(scalar(record.RoughnessTexture), mx::Type::Float, words(record.RoughnessFactor)); });
    } else if (open_pbr) {
        const auto &o = record.OpenPbr;
        input("base_weight", mx::Type::Float, words(o.BaseWeight));
        input("base_diffuse_roughness", mx::Type::Float, words(o.DiffuseRoughness));
        scaled(PbrInput::Metallic, record.MetallicFactor, record.MetallicTexture);
        scaled(PbrInput::Specular, record.Specular.Factor, record.Specular.Texture);
        tinted(PbrInput::SpecularColor, record.Specular.ColorFactor, record.Specular.ColorTexture);
        scaled(PbrInput::Roughness, record.RoughnessFactor, record.RoughnessTexture);
        surface(PbrInput::Ior, words(record.Ior), nullptr, [] { return mx::Source{}; });
        surface(PbrInput::AnisotropyStrength, words(record.Anisotropy.Strength), nullptr, [] { return mx::Source{}; });
        if (textured(record.Transmission.Texture.Texture)) output("transmission_weight", mx::Type::Float, times(scalar(record.Transmission.Texture), mx::Type::Float, words(record.Transmission.Factor)));
        else input("transmission_weight", mx::Type::Float, words(record.Transmission.Factor));
        input("transmission_color", mx::Type::Color3, color(record.Volume.AttenuationColor));
        input("transmission_depth", mx::Type::Float, words(record.Volume.AttenuationDistance));
        input("transmission_scatter", mx::Type::Color3, color(o.TransmissionScatter));
        input("transmission_scatter_anisotropy", mx::Type::Float, words(o.TransmissionScatterAnisotropy));
        input("transmission_dispersion_scale", mx::Type::Float, words(record.Dispersion));
        input("transmission_dispersion_abbe_number", mx::Type::Float, words(o.DispersionAbbe));
        surface(PbrInput::SubsurfaceWeight, words(o.SubsurfaceWeight), nullptr, [] { return mx::Source{}; });
        surface(PbrInput::SubsurfaceColor, color(o.SubsurfaceColor), nullptr, [] { return mx::Source{}; });
        input("subsurface_radius", mx::Type::Float, words(o.SubsurfaceRadius));
        input("subsurface_radius_scale", mx::Type::Color3, color(o.SubsurfaceRadiusScale));
        input("subsurface_scatter_anisotropy", mx::Type::Float, words(o.SubsurfaceAnisotropy));
        input("fuzz_weight", mx::Type::Float, words(o.FuzzWeight));
        tinted(PbrInput::SheenColor, record.Sheen.ColorFactor, record.Sheen.ColorTexture);
        scaled(PbrInput::SheenRoughness, record.Sheen.RoughnessFactor, record.Sheen.RoughnessTexture);
        scaled(PbrInput::Clearcoat, record.Clearcoat.Factor, record.Clearcoat.Texture);
        surface(PbrInput::CoatColor, color(o.CoatColor), nullptr, [] { return mx::Source{}; });
        scaled(PbrInput::ClearcoatRoughness, record.Clearcoat.RoughnessFactor, record.Clearcoat.RoughnessTexture);
        input("coat_roughness_anisotropy", mx::Type::Float, words(o.CoatAnisotropy));
        input("coat_ior", mx::Type::Float, words(o.CoatIor));
        input("coat_darkening", mx::Type::Float, words(o.CoatDarkening));
        scaled(PbrInput::Iridescence, record.Iridescence.Factor, record.Iridescence.Texture);
        surface(PbrInput::IridescenceThickness, words(record.Iridescence.ThicknessMaximum), nullptr, [] { return mx::Source{}; });
        input("thin_film_ior", mx::Type::Float, words(record.Iridescence.Ior));
        input("emission_luminance", mx::Type::Float, words(record.EmissiveStrength));
        tinted(PbrInput::Emissive, record.EmissiveFactor, record.EmissiveTexture);
        const auto *opacity = record.AlphaMode == MaterialAlphaMode::Opaque ? nullptr : &record.OpacityTexture.Texture;
        surface(PbrInput::Alpha, words(record.BaseColorFactor.w), opacity, [&] { return times(scalar(record.OpacityTexture), mx::Type::Float, words(record.BaseColorFactor.w)); });
        input("geometry_thin_walled", mx::Type::Boolean, mx::Value{std::vector<uint32_t>{record.Volume.ThicknessFactor == 0.f ? 1u : 0u}});
        surface(PbrInput::Normal, mx::Value{std::string{}}, &record.NormalTexture, [&] { return normal(record.NormalTexture, record.NormalScale); });
        surface(PbrInput::ClearcoatNormal, mx::Value{std::string{}}, &record.Clearcoat.NormalTexture, [&] { return normal(record.Clearcoat.NormalTexture, record.Clearcoat.NormalScale); });
    } else {
        scaled(PbrInput::Metallic, record.MetallicFactor, record.MetallicTexture);
        scaled(PbrInput::Roughness, record.RoughnessFactor, record.RoughnessTexture);
        surface(PbrInput::Normal, mx::Value{std::string{}}, &record.NormalTexture, [&] { return normal(record.NormalTexture, record.NormalScale); });
        // The occlusion is one plus its strength times the texture's value less one.
        surface(PbrInput::Occlusion, mx::Value{std::string{}}, &record.OcclusionTexture.Texture, [&] {
            const auto less = node("subtract", {{"in1", scalar(record.OcclusionTexture), mx::Type::Float}, {"in2", words(1.f), mx::Type::Float}});
            return node("add", {{"in1", times(less, mx::Type::Float, words(record.OcclusionStrength)), mx::Type::Float}, {"in2", words(1.f), mx::Type::Float}});
        });
        if (textured(record.Transmission.Texture.Texture)) output("transmission", mx::Type::Float, times(scalar(record.Transmission.Texture), mx::Type::Float, words(record.Transmission.Factor)));
        else input("transmission", mx::Type::Float, words(record.Transmission.Factor));
        scaled(PbrInput::Specular, record.Specular.Factor, record.Specular.Texture);
        tinted(PbrInput::SpecularColor, record.Specular.ColorFactor, record.Specular.ColorTexture);
        surface(PbrInput::Ior, words(record.Ior), nullptr, [] { return mx::Source{}; });
        // The alpha mode decides whether the alpha covers, so an opaque material's alpha holds its opacity texture too.
        surface(PbrInput::Alpha, words(record.BaseColorFactor.w), &record.OpacityTexture.Texture, [&] { return times(scalar(record.OpacityTexture), mx::Type::Float, words(record.BaseColorFactor.w)); });
        input("alpha_mode", mx::Type::Integer, mx::Value{std::vector<uint32_t>{uint32_t(record.AlphaMode)}});
        input("alpha_cutoff", mx::Type::Float, words(record.AlphaCutoff));
        scaled(PbrInput::Iridescence, record.Iridescence.Factor, record.Iridescence.Texture);
        input("iridescence_ior", mx::Type::Float, words(record.Iridescence.Ior));
        // The thickness texture maps from the minimum thickness to the maximum.
        surface(PbrInput::IridescenceThickness, words(record.Iridescence.ThicknessMaximum), &record.Iridescence.ThicknessTexture.Texture, [&] {
            const auto range = times(scalar(record.Iridescence.ThicknessTexture), mx::Type::Float, words(record.Iridescence.ThicknessMaximum - record.Iridescence.ThicknessMinimum));
            return node("add", {{"in1", range, mx::Type::Float}, {"in2", words(record.Iridescence.ThicknessMinimum), mx::Type::Float}});
        });
        tinted(PbrInput::SheenColor, record.Sheen.ColorFactor, record.Sheen.ColorTexture);
        scaled(PbrInput::SheenRoughness, record.Sheen.RoughnessFactor, record.Sheen.RoughnessTexture);
        scaled(PbrInput::Clearcoat, record.Clearcoat.Factor, record.Clearcoat.Texture);
        scaled(PbrInput::ClearcoatRoughness, record.Clearcoat.RoughnessFactor, record.Clearcoat.RoughnessTexture);
        surface(PbrInput::ClearcoatNormal, mx::Value{std::string{}}, &record.Clearcoat.NormalTexture, [&] { return normal(record.Clearcoat.NormalTexture, record.Clearcoat.NormalScale); });
        tinted(PbrInput::Emissive, record.EmissiveFactor, record.EmissiveTexture);
        input("emissive_strength", mx::Type::Float, words(record.EmissiveStrength));
        scaled(PbrInput::Thickness, record.Volume.ThicknessFactor, record.Volume.ThicknessTexture);
        // A zero attenuation distance is infinite, which the shader's default gives.
        if (record.Volume.AttenuationDistance > 0.f) input("attenuation_distance", mx::Type::Float, words(record.Volume.AttenuationDistance));
        input("attenuation_color", mx::Type::Color3, color(record.Volume.AttenuationColor));
        // The anisotropy texture holds the direction mapped to [0, 1] in its red and green channels, rotated by the rotation, and the strength in its blue channel.
        const auto &anisotropy = record.Anisotropy.Texture;
        surface(PbrInput::AnisotropyStrength, words(record.Anisotropy.Strength), &anisotropy, [&] { return times(sample(anisotropy, mx::Type::Float, 2u), mx::Type::Float, words(record.Anisotropy.Strength)); });
        surface(PbrInput::AnisotropyRotation, words(record.Anisotropy.Rotation), &anisotropy, [&] {
            const auto direction = [&](uint32_t c) { return node("subtract", {{"in1", times(sample(anisotropy, mx::Type::Float, c), mx::Type::Float, words(2.f)), mx::Type::Float}, {"in2", words(1.f), mx::Type::Float}}); };
            const auto angle = node("atan2", {{"iny", direction(1u), mx::Type::Float}, {"inx", direction(0u), mx::Type::Float}});
            return node("add", {{"in1", angle, mx::Type::Float}, {"in2", words(record.Anisotropy.Rotation), mx::Type::Float}});
        });
        // The record's dispersion and diffuse transmission are extensions where they differ from their defaults, each a value or a graph output of its scaled texture.
        const auto &diffuse = record.DiffuseTransmission;
        extension("dispersion", mx::Type::Float, words(record.Dispersion), record.Dispersion == 0.f, nullptr, [] { return mx::Source{}; });
        extension("diffuse_transmission", mx::Type::Float, words(diffuse.Factor), diffuse.Factor == 0.f, &diffuse.Texture.Texture, [&] { return times(scalar(diffuse.Texture), mx::Type::Float, words(diffuse.Factor)); });
        extension("diffuse_transmission_color", mx::Type::Color3, color(diffuse.ColorFactor), diffuse.ColorFactor == vec3{1}, &diffuse.ColorTexture, [&] { return times(sample(diffuse.ColorTexture, mx::Type::Color3), mx::Type::Color3, color(diffuse.ColorFactor)); });
    }
    // A coordinate set that the material reads by another primvar than its index's own reads that primvar by name.
    if (const auto *sets = r.try_get<const MaterialUvSets>(material)) {
        const auto by_name = *mx::FindDeclaration(lib, "geompropvalue", std::array{mx::TypedInput{"geomprop", mx::Type::String}}, mx::Type::Vector2);
        for (auto &written : nodes) {
            const auto &d = lib.Declarations[written.Declaration];
            if (d.Node != "texcoord") continue;
            const auto index = std::ranges::find(written.Inputs, PortOf(d, "index"), &mx::GraphInput::Input);
            const auto *value = index == written.Inputs.end() ? nullptr : std::get_if<mx::Value>(&index->Source);
            if (index != written.Inputs.end() && !value) continue;
            const auto set = value ? std::get<std::vector<uint32_t>>(*value).front() : 0u;
            if (set >= sets->Names.size() || sets->Names[set] == UvSetName(set)) continue;
            written = {.Name = std::move(written.Name), .Declaration = by_name, .Inputs = {{PortOf(lib.Declarations[by_name], "geomprop"), mx::Value{sets->Names[set]}}}};
        }
    }
    return document;
}

std::expected<std::string, std::string> WriteMaterialX(const state::Registry &r, state::Entity material) {
    const auto document = MaterialXOf(r, material, r.Resources.get<const MaterialRecords>().GetSpan<PBRMaterial>()[r.get<const Material>(material).Index]);
    if (!document) return std::unexpected{document.error()};
    const auto &lib = mx::Libraries();
    const auto declarations = document->Graph.Nodes | std::views::transform(&mx::GraphNode::Declaration) | std::ranges::to<std::vector>();
    const auto definitions = mx::OwnDefinitions(lib, declarations);
    if (!definitions) return std::unexpected{std::format("Material '{}': {}", document->Name, definitions.error())};
    return mx::WriteMaterial(lib, *document, *definitions);
}

MaterialBake BakeMaterialInputs(state::Registry &r, uint32_t size, std::string_view surface_format, std::string_view exported) {
    MaterialBake bake;
    if (r.view<const MaterialProgram>().empty()) return bake;
    auto &meshes = r.Resources.get<MeshStore>();
    auto &buffers = r.Resources.get<GpuBuffers>();
    auto &drivers = ops::GetDrivers(r);
    const auto materials = MaterialsByIndex(r);
    const auto frame = r.get<const TimelinePlayback>(state::Document).CurrentFrame;
    const float time = animation::FrameSeconds(r, frame);
    // Submits the program `record(chain, images, output_slot)` records for the graph's input `socket`, and reads back the texels it wrote as a baked input.
    const auto bake_input = [&](uint16_t socket, const OpGraph &graph, state::Entity mesh, auto &&record) {
        const auto components = mx::Words(SurfaceInputType(socket));
        const auto stride = ops::TexelStride(components);
        const mtl::Buffer output{buffers.Ctx, uint64_t(size) * size * stride * sizeof(float), mtl::BufferLifetime::Workspace};
        const auto images = graph.Images | std::views::transform([&](const OpImage &image) { return DocumentImage(r, image.Read).Texture; }) | std::ranges::to<std::vector>();
        mtl::ComputeChain chain{meshes.BufferContext()};
        record(chain, images, output.Slot);
        chain.Submit();
        const auto texels = output.GetSpan<float>({0u, size * size * stride});
        BakedInput input{.Input = PbrInput(socket), .Mesh = mesh, .Width = size, .Height = size, .Components = components};
        input.Texels.reserve(size_t(size) * size * components);
        for (uint32_t t = 0; t < size * size; ++t) input.Texels.append_range(texels.subspan(size_t(t) * stride, components));
        return std::make_shared<const BakedInput>(std::move(input));
    };
    // A material's inputs that bake: the graph of each, its program over the unit square where its values depend on no mesh, and that program's bake.
    struct BakingInput {
        uint16_t Socket;
        OpGraph Graph;
        const ops::Compiled *Square;
        std::shared_ptr<const BakedInput> Shared;
    };
    struct Baking {
        std::vector<BakingInput> Inputs;
        uint32_t Values; // The word of the op value store its programs read their values from
    };
    // Each input bakes from a program of its own.
    std::map<state::Entity, Baking> bakings;
    const auto compile = [&](state::Entity material) {
        const auto [held, added] = bakings.try_emplace(material);
        if (!added) return;
        auto &baking = held->second;
        const auto [plan, layout, surface, outputs, sockets] = LinksOf(r, material);
        const auto *block = r.try_get<const OpValueBlock>(material);
        baking.Values = block ? block->Block.Offset : 0u;
        for (size_t o = 0; o < outputs.size(); ++o) {
            // The flat surface holds no subsurface weight, subsurface color, coat color or varying IOR.
            if (const auto input = PbrInput(sockets[o]); input == PbrInput::SubsurfaceWeight || input == PbrInput::SubsurfaceColor || input == PbrInput::CoatColor || input == PbrInput::Ior) {
                bake.Unbaked.push_back(std::format("Material '{}' computes its {}, which {} does not hold, so {} without it", r.get<const Material>(material).Name, detail::SurfaceSockets[sockets[o]].Name, surface_format, exported));
                continue;
            }
            auto graph = SurfaceGraph(r, plan, layout, std::span{outputs}.subspan(o, 1u), std::span{sockets}.subspan(o, 1u), surface);
            const auto &compiled = ops::CompileShared(drivers, graph.Graph, ops::Domain::Texel);
            if (!compiled.Program) {
                const auto input = detail::SurfaceSockets[sockets[o]].Name;
                bake.Unbaked.push_back(std::format("Material '{}' computes its {} from a node that does not evaluate on texels, so the {} exports as the material's value", r.get<const Material>(material).Name, input, input));
                continue;
            }
            // An input that reads nothing of a mesh but its first texture coordinates bakes once over the unit square.
            constexpr uint32_t MeshFields = OpNeedsPosition | OpNeedsNormal | OpNeedsTangent | OpNeedsColor | OpNeedsIndex;
            const bool independent = !(compiled.Program->Needs & MeshFields) && compiled.Program->Attributes.empty() && ReadsFirstTexcoords(r, plan, graph);
            const auto *square = independent ? &ops::CompileShared(drivers, graph.Graph, ops::Domain::Uv) : nullptr;
            baking.Inputs.push_back({sockets[o], std::move(graph), square, {}});
        }
        const auto computed = baking.Inputs | std::views::transform([](const BakingInput &input) { return PbrInput(input.Socket); }) | std::ranges::to<std::vector>();
        if (auto conflict = gltf::BakeConflict(r, material, computed)) {
            bake.Unbaked.push_back(std::format("{}, so the material exports with its values", *conflict));
            baking.Inputs.clear();
        }
    };
    std::vector<state::Entity> mesh_entities{std::from_range, r.view<const EvaluatedMesh>()};
    for (const auto [_, owned] : r.view<const GraphOwnedMesh>().each()) {
        if (r.valid(owned.MeshEntity)) mesh_entities.push_back(owned.MeshEntity);
    }
    SortUnique(mesh_entities);
    // Calls `visit(mesh_entity, record id, material)` for each material that computes inputs on each mesh that draws triangles with it.
    const auto each_drawn = [&](auto &&visit) {
        for (const auto mesh_entity : mesh_entities) {
            const auto id = GetMesh(r, mesh_entity).GetStoreId();
            const auto &record = meshes.Get(id);
            if (!record.TriangleCount) continue;
            std::vector<uint32_t> indices{std::from_range, meshes.Arenas().PrimitiveMaterials.Get(record.PrimitiveMaterials)};
            SortUnique(indices);
            for (const auto index : indices) {
                const auto material = index < materials.size() ? materials[index] : state::Null;
                const auto *program = material != state::Null ? r.try_get<const MaterialProgram>(material) : nullptr;
                if (program && program->Program) visit(mesh_entity, id, material);
            }
        }
    };
    // The programs of every drawn material link in one batch, then each input that bakes over the unit square bakes once.
    each_drawn([&](state::Entity, uint32_t, state::Entity material) { compile(material); });
    ops::LinkCompiled(r, drivers);
    for (auto &[material, baking] : bakings) {
        for (auto &input : baking.Inputs) {
            if (input.Square && input.Square->Program) input.Shared = bake_input(input.Socket, input.Graph, state::Null, [&](auto &chain, const auto &images, auto output) {
                                                           ops::RecordGrid(chain, drivers, *input.Square, {buffers.OpValues.Buffer.Slot, baking.Values + input.Graph.Base}, images, {size, size, 0u}, {output, 0u}, float(frame), time);
                                                       });
        }
    }
    each_drawn([&](state::Entity mesh_entity, uint32_t id, state::Entity material) {
        const auto &baking = bakings.at(material);
        if (baking.Inputs.empty()) return;
        // A texture reads a mesh's first texture coordinates, which a mesh without them lacks.
        if (!meshes.Get(id).CornerUvs[0].Count) {
            bake.Unbaked.push_back(std::format("Mesh '{}' has no texture coordinates, so it exports material '{}' with its values", GetName(r, mesh_entity), r.get<const Material>(material).Name));
            return;
        }
        auto &material_baked = bake.Materials.emplace_back(BakedMaterial{.Material = material, .Mesh = mesh_entity});
        for (const auto &input : baking.Inputs) {
            if (input.Shared) {
                material_baked.Inputs.push_back(input.Shared);
                continue;
            }
            const auto &compiled = ops::CompileShared(drivers, input.Graph.Graph, ops::Domain::Texel);
            material_baked.Inputs.push_back(bake_input(input.Socket, input.Graph, mesh_entity, [&](auto &chain, const auto &images, auto output) {
                ops::RecordTexels(chain, drivers, meshes, id, compiled, {buffers.OpValues.Buffer.Slot, baking.Values + input.Graph.Base}, MaterialAttributes(meshes, id, ops::Domain::Texel, compiled.Program->Attributes), images, {0u, size, size, size}, {output, 0u}, float(frame), time);
            }));
        }
    });
    return bake;
}

void RegisterMaterialGraphHandlers(state::Registry &r) {
    using state::On;
    r.Resources.emplace<MaterialPatterns>();
    auto &changes = r.Resources.emplace<MaterialGraphChanges>();
    changes.Changed.bind(r)
        .on<MaterialGraph>(On::Create | On::Update | On::Destroy)
        .on<GraphNode>(On::Create | On::Update)
        .on<GraphNodes>(On::Create | On::Update)
        .on<SubgraphNode>(On::Update)
        .on<SubgraphInterface>(On::Create | On::Update)
        .on<NodeInputs>(On::Update)
        .on<Op>(On::Update)
        .on<OpValueBlock>(On::Create | On::Update)
        .on<Material>(On::Create | On::Update | On::Destroy)
        .on<Image>(On::Create | On::Update | On::Destroy);
    changes.Meshes.bind(r).on<MeshGeometryDirty>(On::Create | On::Update).on<EvaluatedMesh>(On::Create | On::Update).on<MeshHandle>(On::Create | On::Update).on<MeshMaterialAssignment>(On::Create | On::Update);
}

void NoteMaterialValues(state::Registry &r) { ++r.Resources.get<MaterialGraphChanges>().Revision; }
void NotePatternImages(state::Registry &r, std::span<const state::Entity> images) {
    auto &changes = r.Resources.get<MaterialGraphChanges>().Changed;
    for (const auto image : images) changes.emplace(image);
}
uint64_t MaterialsRevision(const state::Registry &r) { return r.Resources.get<const MaterialGraphChanges>().Revision; }

void SettleMaterialGraphs(state::Registry &r) {
    auto &all_changes = r.Resources.get<MaterialGraphChanges>();
    auto &changes = all_changes.Changed;
    // A registry that borrows its shading compiles nothing, and its patterns follow the owner's materials and its own meshes.
    if (!OwnsShading(r)) {
        const auto revision = ShadingRegistry(r).Resources.get<const MaterialGraphChanges>().Revision;
        const bool meshes = !all_changes.Meshes.empty();
        all_changes.Meshes.clear();
        changes.clear();
        if (std::exchange(all_changes.Borrowed, revision) == revision && !meshes) return;
        WritePatterns(r);
        r.Resources.get<RenderChanges>().Materials.emplace(state::Document);
        return;
    }
    // A mesh's change reaches the attribute tables of the patterns that read named attributes.
    const bool attributes = !all_changes.Meshes.empty() && std::ranges::any_of(r.view<const MaterialProgram>(), [&](state::Entity e) { return !r.get<const MaterialProgram>(e).Attributes.empty(); });
    all_changes.Meshes.clear();
    // A graph, a material record or an attribute table a preview shows changed.
    if (!changes.empty() || attributes || AnyChanged(r.Resources.get<const RenderChanges>().Materials)) ++all_changes.Revision;
    if (changes.empty() && !attributes) return;
    std::vector<state::Entity> materials;
    bool patterns = r.Resources.get<const MaterialPatterns>().Records || !r.view<const MaterialProgram>().empty();
    bool subgraphs = false;
    for (const auto e : changes) {
        const auto *node = r.valid(e) ? r.try_get<const GraphNode>(e) : nullptr;
        const auto graph = node ? node->Graph : e;
        subgraphs |= r.valid(graph) && r.all_of<Subgraph>(graph);
        if (r.valid(graph) && r.all_of<MaterialGraph>(graph)) materials.push_back(graph);
        // A material whose graph is gone computes nothing.
        else if (r.valid(e) && r.all_of<MaterialProgram>(e)) r.remove<MaterialProgram>(e);
    }
    // A change inside a subgraph reaches every graph that may use it.
    if (subgraphs) materials.append_range(r.view<const MaterialGraph>());
    SortUnique(materials);
    CompileMaterials(r, materials);
    patterns |= !materials.empty() || attributes;
    changes.clear();
    if (!patterns) return;
    if (WritePatterns(r)) r.Resources.get<RenderChanges>().Materials.emplace(state::Document);
}

void ResetPrograms(state::Registry &r) {
    // A borrower's owner compiled its programs when it settled at the epoch.
    if (OwnsShading(r)) {
        std::vector<state::Entity> materials{std::from_range, r.view<const MaterialGraph>()};
        SortUnique(materials);
        CompileMaterials(r, materials);
    }
    if (WritePatterns(r)) r.Resources.get<RenderChanges>().Materials.emplace(state::Document);
}

namespace {
// The node at `path` in the material's graph and the type of its first output, where a preview can show the output as a color.
std::optional<std::tuple<CookPlan, OpLayout, uint32_t, uint16_t, mx::Type>> PreviewOutput(const state::Registry &r, state::Entity material, std::span<const state::Entity> path) {
    if (!r.valid(material) || !r.all_of<MaterialGraph>(material)) return {};
    auto plan = Plan(r, material);
    const auto node = IndexOf(plan, path);
    if (node == NoNode || !IsInlineOp(r, plan, node)) return {};
    auto layout = LayoutOf(r, plan);
    const auto socket = uint16_t(DefinitionOf(Authored(r, plan.Nodes[node]).get<const Op>(plan.Nodes[node].Entity).Node)->Inputs);
    const auto type = OutputType(r, plan, layout, node, socket);
    if (!type || mx::Words(*type) == 0u || mx::Words(*type) > 4u) return {};
    return std::tuple{std::move(plan), std::move(layout), node, socket, *type};
}
} // namespace

bool HasPreviewValue(state::Registry &r, state::Entity material, std::span<const state::Entity> path) {
    auto &changes = r.Resources.get<MaterialGraphChanges>();
    if (auto &checked = changes.Checked; !checked || checked->Revision != changes.Revision || checked->Material != material || !std::ranges::equal(checked->Path, path)) {
        checked = {material, {path.begin(), path.end()}, changes.Revision, PreviewOutput(r, material, path).has_value()};
    }
    return changes.Checked->Value;
}

void ShowNodeValue(state::Registry &r, state::Registry &borrower, state::Entity material, std::span<const state::Entity> path) {
    auto &value = borrower.Resources.get<MaterialGraphChanges>().Value;
    value.reset();
    if (const auto output = PreviewOutput(r, material, path)) {
        const auto &[plan, layout, node, socket, type] = *output;
        auto graph = OpGraphOf(r, plan, layout, std::array{std::pair{node, socket}}, FiltersOf(r, plan));
        // The output reaches a color through the conversions MaterialX declares: a number as a gray, and a vector's first three components as red, green and blue.
        using enum mx::Type;
        if (type == Integer || type == Boolean) ConvertOutput(graph, 0u, Float, node);
        if (type == Vector2 || type == Vector4) ConvertOutput(graph, 0u, Vector3, node);
        if (type != Color3) ConvertOutput(graph, 0u, Color3, node);
        auto &drivers = ops::GetDrivers(r);
        const auto &compiled = ops::CompileShared(drivers, graph.Graph, ops::Domain::Surface);
        ops::LinkCompiled(r, drivers);
        if (compiled.Program) {
            value.emplace(material, MaterialProgram{.Program = *compiled.Index, .Needs = compiled.Program->Needs, .Inputs = 1u << uint32_t(PbrInput::BaseColor), .Words = 3u, .Base = graph.Base, .Images = graph.Images | std::views::transform(&OpImage::Read) | std::ranges::to<std::vector>(), .Attributes = compiled.Program->Attributes});
        }
    }
    if (WritePatterns(borrower)) borrower.Resources.get<RenderChanges>().Materials.emplace(state::Document);
}
} // namespace graph
