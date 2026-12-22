#include "graph/OpNodes.h"
#include "SortUnique.h"
#include "Variant.h"
#include "action/Errors.h"
#include "action/Nodes.h"
#include "animation/Clips.h"
#include "animation/Fields.h"
#include "animation/Keying.h"
#include "graph/MaterialGraphs.h"
#include "materialx/Flatten.h"
#include "ml/Models.h"
#include "render/GpuBuffers.h"
#include "render/Textures.h"
#include "state/Registry.h"

namespace graph {
namespace {
using TypePair = std::pair<DataType, mx::Type>;
constexpr TypePair ValueTypes[]{
    {DataType::Bool, mx::Type::Boolean},
    {DataType::Int, mx::Type::Integer},
    {DataType::Float, mx::Type::Float},
    {DataType::Vec2, mx::Type::Vector2},
    {DataType::Vec3, mx::Type::Vector3},
    {DataType::Vec4, mx::Type::Vector4},
    {DataType::Color3, mx::Type::Color3},
    {DataType::Color4, mx::Type::Color4},
    {DataType::Matrix33, mx::Type::Matrix33},
    {DataType::Matrix44, mx::Type::Matrix44},
    {DataType::Image, mx::Type::Filename},
    {DataType::Bsdf, mx::Type::Bsdf},
    {DataType::Edf, mx::Type::Edf},
    {DataType::Vdf, mx::Type::Vdf},
};
// PostedOps take a posted result, and ModelOps, like ml::Estimators, compute in the cook.
constexpr std::string_view PostedOps[]{"text2image", "edit", "image2mask", "image2text", "text2text"}, ModelOps[]{"denoise", "cutout", "upscale"};
constexpr std::array StoredOps{
    StoredOp{"selection", StoredDomainRule::Selection, StoredJob::Selection},
    StoredOp{"curvature", StoredDomainRule::Vertex, StoredJob::Curvature},
    StoredOp{"boundary", StoredDomainRule::Text, StoredJob::Boundary},
    StoredOp{"convertdomain", StoredDomainRule::SourceTarget, StoredJob::Convert},
    StoredOp{"adjacent", StoredDomainRule::Text, StoredJob::Adjacent},
    StoredOp{"linked", StoredDomainRule::Text, StoredJob::Components, FieldAdjacency::Domain},
    StoredOp{"edgeloop", StoredDomainRule::Edge, StoredJob::Components, FieldAdjacency::EdgeLoop},
    StoredOp{"edgering", StoredDomainRule::Edge, StoredJob::Components, FieldAdjacency::EdgeRing},
};
struct NameHash {
    using is_transparent = void;
    size_t operator()(std::string_view name) const { return std::hash<std::string_view>{}(name); }
};
bool HasValues(const mx::Declaration &d) {
    return !d.Outputs.empty() && std::ranges::none_of(d.Outputs, [](const mx::Port &port) { return mx::MetalType(port.Type).empty(); });
}
bool IsHeld(mx::Type type) { return type == mx::Type::Filename || type == mx::Type::String; }
bool HasResults(const mx::Declaration &d, bool filter) {
    return !d.Outputs.empty() && std::ranges::all_of(d.Outputs, [&](const mx::Port &port) { return !mx::MetalType(port.Type).empty() || port.Type == mx::Type::Filename || mx::Distribution(port.Type) || (filter && port.Type == mx::Type::String); });
}
// Return the intersection of supported domains and include native dependencies.
ops::Domains AddNativeReads(const mx::Library &lib, uint32_t declaration, OpDefinition &definition) {
    ops::Domains domains = ops::AllDomains;
    for (const auto &node : mx::Flatten(lib, declaration).Nodes) {
        const auto &native = lib.Declarations[node.Declaration];
        if (!std::holds_alternative<mx::Native>(lib.Implementations[node.Declaration]) || !HasValues(native)) continue;
        domains &= ops::Availability(lib, node.Declaration);
        definition.ReadsFrame |= native.Node == "frame";
        definition.ReadsTime |= native.Node == "time";
    }
    return domains;
}
std::optional<OpDefinition> Define(std::string_view node) {
    const auto &lib = mx::Libraries();
    const auto declarations = mx::NodeDeclarations(lib, node);
    if (declarations.empty()) return {};
    // Treat an input as uniform only when all declarations require a scalar, image or secondary filter parameter.
    // A filter's non-uniform string inputs and its string outputs are text sockets, and an unlinked input reads its own text.
    // Selection defaults to the node's selection outside MaterialX.
    struct Port {
        const char *Name;
        DataTypes Types;
        bool Reads{}, Single{true}, Selection{};
    };
    std::vector<Port> inputs, outputs;
    const auto merge = [](std::vector<Port> &ports, const mx::Port &port, DataType type) -> Port & {
        auto found = std::ranges::find(ports, std::string_view{port.Name}, [](const Port &p) { return std::string_view{p.Name}; });
        if (found == ports.end()) found = ports.insert(ports.end(), {port.Name.c_str(), 0u});
        found->Types |= TypeBit(type);
        return *found;
    };
    const bool stored = StoredOpOf(node), filter = IsModelOp(node) || node == "blur" || node == "documentimage";
    OpDefinition definition{.Stored = stored, .Filter = filter};
    for (const auto d : declarations) {
        const auto &declaration = lib.Declarations[d];
        if (!filter && std::ranges::contains(declaration.Outputs, mx::Type::Filename, &mx::Port::Type)) continue;
        for (const auto &port : declaration.Inputs) {
            if (const auto type = DataTypeOf(port.Type)) {
                auto &merged = merge(inputs, port, *type);
                merged.Reads |= port.DefaultGeomProp.has_value();
                merged.Single &= (stored && port.Uniform) || *type == DataType::Image || (filter && &port != &declaration.Inputs.front());
                merged.Selection |= declaration.Node == "selection" && &port == &declaration.Inputs.front();
            } else if (port.Type == mx::Type::String) {
                if (filter && !port.Uniform) merge(inputs, port, DataType::String);
                if (!std::ranges::contains(definition.Texts, std::string_view{port.Name}, &std::pair<std::string_view, mx::Type>::first)) definition.Texts.emplace_back(port.Name, port.Type);
            }
        }
        for (const auto &port : declaration.Outputs) {
            if (const auto type = DataTypeOf(port.Type)) merge(outputs, port, *type);
            else if (filter && port.Type == mx::Type::String) merge(outputs, port, DataType::String);
        }
        const auto domains = stored ? ops::MeshDomains : filter ? ops::AllDomains :
                                                                  AddNativeReads(lib, d, definition);
        definition.Source |= domains != ops::AllDomains;
        if (HasValues(declaration)) definition.Domains |= domains;
        else if (std::ranges::any_of(declaration.Outputs, [](const auto &p) { return mx::Distribution(p.Type); })) definition.Domains |= ops::DomainBit(ops::Domain::Surface);
    }
    if (node == "UsdUVTexture") definition.Texts.emplace_back("sourceColorSpace", mx::Type::String);
    const auto signature = [&](uint32_t d) {
        std::vector<std::pair<std::string_view, mx::Type>> types;
        for (const auto &port : lib.Declarations[d].Inputs) types.emplace_back(port.Name, port.Type);
        return types;
    };
    const auto output_types = [&](uint32_t d) { return lib.Declarations[d].Outputs | std::views::transform(&mx::Port::Type) | std::ranges::to<std::vector>(); };
    for (size_t i = 0; i < declarations.size(); ++i) {
        for (size_t j = i + 1u; j < declarations.size(); ++j) definition.StoresOutput |= signature(declarations[i]) == signature(declarations[j]) && output_types(declarations[i]) != output_types(declarations[j]);
        const auto &outputs = lib.Declarations[declarations[i]].Outputs;
        if (outputs.size() == 1u && !std::ranges::contains(definition.OutputTypes, outputs[0].Type)) definition.OutputTypes.push_back(outputs[0].Type);
    }
    definition.StoresOutput &= !definition.OutputTypes.empty();
    for (const auto &port : inputs) {
        definition.Sockets.push_back({.Types = port.Types, .Direction = SocketDirection::In, .Varies = !port.Single, .Name = port.Name, .Selection = port.Selection});
        definition.ReadsUnset.push_back(port.Reads);
    }
    for (const auto &port : outputs) definition.Sockets.push_back({.Types = port.Types, .Direction = SocketDirection::Out, .Name = port.Name});
    definition.Inputs = uint16_t(inputs.size());
    return definition;
}

std::optional<mx::Type> TextType(const OpDefinition &definition, std::string_view name) {
    const auto found = std::ranges::find(definition.Texts, name, &std::pair<std::string_view, mx::Type>::first);
    return found == definition.Texts.end() ? std::nullopt : std::optional{found->second};
}
std::span<const uint32_t> ReadDefault(mx::Type type) {
    const auto &lib = mx::Libraries();
    const std::array inputs{mx::TypedInput{"geomprop", mx::Type::String}};
    const auto &ports = lib.Declarations[*mx::FindDeclaration(lib, "geompropvalue", inputs, type)].Inputs;
    return std::get<std::vector<uint32_t>>(std::ranges::find(ports, "default", &mx::Port::Name)->Default);
}
void CopyWords(std::span<uint32_t> dst, std::span<const uint32_t> src) {
    std::fill(std::ranges::copy(src, dst.begin()).out, dst.end(), 0u);
}
// Preserve existing literals by slot and fill other slots from `initial(i)`.
void Reblock(state::Registry &r, state::Entity owner, const OpValueBlock *held, std::vector<OpSlot> slots, uint32_t words, auto &&initial) {
    auto &store = r.Resources.get<GpuBuffers>().OpValues;
    const auto block = store.Allocate(words);
    const auto values = store.GetMutable(block);
    for (size_t i = 0; i < slots.size(); ++i) {
        const auto &slot = slots[i];
        const auto *kept = held && slot.Kind == OpSlotKind::Literal ? FindOpSlot(*held, slot.Node, slot.Input, slot.Type, slot.Kind) : nullptr;
        const auto dst = values.subspan(slot.Offset, mx::Words(slot.Type));
        if (kept) std::ranges::copy(store.Get({held->Block.Offset + kept->Offset, uint32_t(dst.size())}), dst.begin());
        else if (slot.Kind == OpSlotKind::Literal) std::ranges::fill(dst, 0u);
        else CopyWords(dst, initial(i));
    }
    if (held) store.Release(held->Block);
    r.emplace_or_replace<OpValueBlock>(owner, block, std::move(slots));
}
NodeFault FaultOf(ops::Fault fault) {
    switch (fault) {
        case ops::Fault::Unresolved: return NodeFault::Unresolved;
        case ops::Fault::NoValue: return NodeFault::NoValue;
        case ops::Fault::Unavailable: return NodeFault::Unavailable;
        case ops::Fault::Ambiguous: return NodeFault::Ambiguous;
        case ops::Fault::Unstored: return NodeFault::Unstored;
        case ops::Fault::OutputLimit: return NodeFault::OutputLimit;
    }
    std::unreachable();
}
bool IsOp(const CookPlan &plan, uint32_t node) { return node != NoNode && plan.Nodes[node].Kind == KindOf<Op>; }
const Op &OpOf(const state::Registry &r, const CookPlan &plan, uint32_t node) { return Authored(r, plan.Nodes[node]).get<const Op>(plan.Nodes[node].Entity); }
} // namespace

std::optional<uint16_t> InputSocket(const OpDefinition &definition, std::string_view name) {
    for (uint16_t s = 0; s < definition.Inputs; ++s)
        if (definition.Sockets[s].Name == name) return s;
    return {};
}
const StoredOp *StoredOpOf(std::string_view node) {
    const auto found = std::ranges::find(StoredOps, node, &StoredOp::Node);
    return found == StoredOps.end() ? nullptr : &*found;
}
bool IsStoredOp(const state::Registry &r, const CookPlan &plan, uint32_t node) { return IsOp(plan, node) && DefinitionOf(OpOf(r, plan, node).Node)->Stored; }
bool IsInlineOp(const state::Registry &r, const CookPlan &plan, uint32_t node) { return IsOp(plan, node) && !DefinitionOf(OpOf(r, plan, node).Node)->Stored; }
bool IsModelOp(std::string_view node) { return TakesModelResult(node) || std::ranges::contains(ModelOps, node) || std::ranges::contains(ml::Estimators, node, &ml::Estimator::Node); }
bool TakesModelResult(std::string_view node) { return std::ranges::contains(PostedOps, node); }
bool IsFilterOp(const state::Registry &r, const CookPlan &plan, uint32_t node) { return IsOp(plan, node) && DefinitionOf(OpOf(r, plan, node).Node)->Filter; }

std::string_view TextOf(const Op &op, std::string_view input, uint32_t declaration) {
    if (const auto set = op.Texts.find(input); set != op.Texts.end()) return set->second;
    const auto &ports = mx::Libraries().Declarations[declaration].Inputs;
    return std::get<std::string>(std::ranges::find(ports, input, &mx::Port::Name)->Default);
}

std::optional<mx::Type> OutputType(const state::Registry &r, const CookPlan &plan, const OpLayout &layout, uint32_t node, uint16_t socket) {
    const auto &[entity, kind, parent, in_builtin_subgraph] = plan.Nodes[node];
    if (kind == KindOf<Op>) {
        const auto &resolved = layout.Nodes[node];
        const auto output = socket - DefinitionOf(Authored(r, plan.Nodes[node]).get<const Op>(entity).Node)->Inputs;
        if (!resolved.Declaration || resolved.Ports[output] == NoNode) return {};
        return resolved.Outputs[output];
    }
    if (kind == KindOf<Capture> && socket == FieldOutput(kind)) {
        const auto &link = plan.Inputs[plan.InputFirst[node] + 1u];
        if (link.FromNode != NoNode) return OutputType(r, plan, layout, link.FromNode, link.FromSocket);
        return link.Constant ? std::optional{ValueTypeOf(link.Constant->Type)} : std::nullopt;
    }
    const auto types = NodeSockets(plan, node)[socket].Types;
    if (!std::has_single_bit(types) || !(types & (NumericTypes | MatrixTypes | TypeBit(DataType::Image)))) return {};
    return ValueTypeOf(DataType(std::countr_zero(types)));
}

const OpSlot *FindOpSlot(const OpValueBlock &block, std::span<const state::Entity> node, std::string_view input, mx::Type type, OpSlotKind kind) {
    const auto found = std::ranges::find_if(block.Slots, [&](const OpSlot &slot) { return std::ranges::equal(slot.Node, node) && slot.Input == input && slot.Type == type && slot.Kind == kind; });
    return found == block.Slots.end() ? nullptr : &*found;
}

std::optional<DataType> DataTypeOf(mx::Type type) {
    const auto found = std::ranges::find(ValueTypes, type, &TypePair::second);
    return found == std::ranges::end(ValueTypes) ? std::nullopt : std::optional{found->first};
}
mx::Type ValueTypeOf(DataType type) { return type == DataType::String ? mx::Type::String : std::ranges::find(ValueTypes, type, &TypePair::first)->second; }

const OpDefinition *DefinitionOf(std::string_view node) {
    static std::unordered_map<std::string, std::optional<OpDefinition>, NameHash, std::equal_to<>> definitions;
    auto found = definitions.find(node);
    if (found == definitions.end()) found = definitions.emplace(std::string{node}, Define(node)).first;
    return found->second ? &*found->second : nullptr;
}

bool OpVaries(const state::Registry &r, state::Entity node) {
    std::vector<state::Entity> visited;
    // Revisiting a node implies a uniform result because varying inputs end traversal.
    const auto varies = [&](this const auto &self, const state::Registry &at, state::Entity n) -> bool {
        if (std::ranges::contains(visited, n)) return false;
        visited.push_back(n);
        const auto &op = at.get<const Op>(n);
        const auto *definition = DefinitionOf(op.Node);
        const auto &links = at.get<const NodeInputs>(n).Links;
        return definition && OpVaries(*definition, op, [&](uint16_t s) {
                   const auto resolved = ResolveSocket(at, links[s], true);
                   const auto from = resolved.Source.FromNode;
                   if (from == state::Null) return resolved.Constant ? OpInput::Single : OpInput::Unset;
                   const auto &source = *resolved.Registry;
                   return (source.all_of<Op>(from) ? self(source, from) : SocketOf(source, from, resolved.Source.FromSocket).Varies) ? OpInput::Varying : OpInput::Single;
               });
    };
    return varies(r, node);
}

OpLayout LayoutOf(const state::Registry &r, const CookPlan &plan) {
    const auto &lib = mx::Libraries();
    OpLayout layout{.Nodes = std::vector<OpLayout::Node>(plan.Nodes.size())};
    std::vector<mx::TypedInput> given;
    const auto unlinked = [&r](const Op &op, const PlanLink &link, std::string_view name) -> std::optional<mx::Type> {
        if (link.Constant) return ValueTypeOf(link.Constant->Type);
        if (ImageInputOf(r, op, name)) return mx::Type::Filename;
        if (const auto literal = op.Literals.find(name); literal != op.Literals.end()) return literal->second;
        return {};
    };
    for (const auto n : plan.Order) {
        if (!IsOp(plan, n)) continue;
        const auto &op = Authored(r, plan.Nodes[n]).get<const Op>(plan.Nodes[n].Entity);
        const auto *definition = DefinitionOf(op.Node);
        if (!definition) continue;
        given.clear();
        bool reads_fault = false;
        for (uint16_t s = 0; s < definition->Inputs; ++s) {
            const auto &link = plan.Inputs[plan.InputFirst[n] + s];
            const std::string_view name{definition->Sockets[s].Name};
            if (link.FromNode == NoNode) {
                if (const auto type = unlinked(op, link, name)) given.push_back({name, *type});
            } else if (definition->Sockets[s].Types == TypeBit(DataType::Image)) given.push_back({name, mx::Type::Filename});
            else if (const auto type = OutputType(r, plan, layout, link.FromNode, link.FromSocket)) given.push_back({name, *type});
            else reads_fault = true;
        }
        if (reads_fault) continue;
        for (const auto &[name, text] : op.Texts)
            if (const auto type = TextType(*definition, name); type && name != "sourceColorSpace" && !std::ranges::contains(given, std::string_view{name}, &mx::TypedInput::Name)) given.push_back({name, *type});
        const auto resolution = ops::Resolve(lib, op.Node, given, op.Output);
        if (!resolution || !HasResults(lib.Declarations[resolution->Declaration], definition->Filter)) continue;
        const auto &declaration = lib.Declarations[resolution->Declaration];
        auto &resolved = layout.Nodes[n];
        resolved.Declaration = resolution->Declaration;
        for (const auto &socket : std::span{definition->Sockets}.subspan(definition->Inputs)) {
            const auto port = std::ranges::find(declaration.Outputs, std::string_view{socket.Name}, &mx::Port::Name);
            resolved.Ports.push_back(port == declaration.Outputs.end() ? NoNode : uint32_t(port - declaration.Outputs.begin()));
            resolved.Outputs.push_back(port == declaration.Outputs.end() ? mx::Type::MultiOutput : port->Type);
        }
    }
    const auto add = [&](uint32_t n, std::string_view input, mx::Type type, OpSlotKind kind, std::optional<uint16_t> socket = {}) {
        layout.Slots.push_back({n, std::string{input}, type, kind, layout.Words, socket});
        layout.Words += mx::Words(type);
    };
    // Follow compiler slot order, then append field defaults and unused literals.
    std::vector<std::string_view> placed;
    for (uint32_t n = 0; n < plan.Nodes.size(); ++n) {
        if (!IsOp(plan, n)) continue;
        const auto &op = Authored(r, plan.Nodes[n]).get<const Op>(plan.Nodes[n].Entity);
        const auto *definition = DefinitionOf(op.Node);
        const auto literal = plan.Nodes[n].Parent == NoNode ? OpSlotKind::Literal : OpSlotKind::Copy;
        auto &resolved = layout.Nodes[n];
        resolved.Values = layout.Words;
        placed.clear();
        if (resolved.Declaration) {
            for (const auto &port : lib.Declarations[*resolved.Declaration].Inputs) {
                const auto socket = InputSocket(*definition, port.Name);
                if (!socket) continue;
                const auto &link = plan.Inputs[plan.InputFirst[n] + *socket];
                if (link.FromNode != NoNode) continue;
                const auto type = unlinked(op, link, port.Name);
                if (!type || *type == mx::Type::Filename) continue;
                add(n, port.Name, *type, link.Constant ? OpSlotKind::Constant : literal, socket);
                if (!link.Constant) placed.push_back(port.Name);
            }
            for (uint16_t s = 0; s < definition->Inputs && !definition->Stored; ++s) {
                const auto &link = plan.Inputs[plan.InputFirst[n] + s];
                if (link.FromNode == NoNode || IsInlineOp(r, plan, link.FromNode)) continue;
                const auto type = *OutputType(r, plan, layout, link.FromNode, link.FromSocket);
                if (!IsHeld(type)) add(n, definition->Sockets[s].Name, type, OpSlotKind::Read);
            }
        }
        for (const auto &[name, type] : op.Literals)
            if (!std::ranges::contains(placed, std::string_view{name})) add(n, name, type, literal, InputSocket(*definition, name));
    }
    return layout;
}

// Cook plans of the same shape share a layout but can read different port overrides.
SocketLink OpLayout::Slot::Source(const state::Registry &r, const CookPlan &plan) const {
    if (!Socket) return {};
    if (Kind != OpSlotKind::Constant) return plan.Nodes[Node].InBuiltinSubgraph ? SocketLink{} : SocketLink{plan.Nodes[Node].Entity, *Socket};
    const auto input = plan.InputFirst[Node] + *Socket;
    const auto read = std::ranges::lower_bound(plan.PortReads, input, {}, &PortRead::Input);
    return read != plan.PortReads.end() && read->Input == input ? PortSource(r, plan, *read) : SocketLink{};
}

std::span<const uint32_t> OpLayout::Slot::Values(const state::Registry &r, const CookPlan &plan) const {
    if (Kind == OpSlotKind::Read) return ReadDefault(Type);
    if (Kind == OpSlotKind::Constant) return std::span{plan.Inputs[plan.InputFirst[Node] + *Socket].Constant->Words}.first(mx::Words(Type));
    const auto &node = plan.Nodes[Node];
    return LiteralWords(Authored(r, node), node.Entity, Input, Type);
}

void LayoutOpValues(state::Registry &r, state::Entity mesh_entity, const CookPlan &plan, const OpLayout &layout) {
    auto &store = r.Resources.get<GpuBuffers>().OpValues;
    const auto *held = r.try_get<const OpValueBlock>(mesh_entity);
    if (layout.Slots.empty()) {
        if (held) r.remove<OpValueBlock>(mesh_entity);
        return;
    }
    const auto same = [&](const OpSlot &a, const OpLayout::Slot &b) { return a.Input == b.Input && a.Type == b.Type && a.Kind == b.Kind && a.Offset == b.Offset && std::ranges::equal(a.Node, PathOf(plan, b.Node)); };
    if (held && std::ranges::equal(held->Slots, layout.Slots, same)) {
        for (const auto &slot : layout.Slots) {
            if (slot.Kind == OpSlotKind::Literal) continue;
            const auto values = slot.Values(r, plan);
            const Range range{held->Block.Offset + slot.Offset, mx::Words(slot.Type)};
            if (!std::ranges::equal(store.Get(range), values)) CopyWords(store.GetMutable(range), values);
        }
        return;
    }
    auto slots = layout.Slots | std::views::transform([&](const OpLayout::Slot &slot) { return OpSlot{{std::from_range, PathOf(plan, slot.Node)}, slot.Input, slot.Type, slot.Kind, slot.Offset}; }) | std::ranges::to<std::vector>();
    Reblock(r, mesh_entity, held, std::move(slots), layout.Words, [&](size_t i) { return layout.Slots[i].Values(r, plan); });
}

void LayoutSubgraphValues(state::Registry &r, state::Entity definition) {
    const auto *held = r.try_get<const OpValueBlock>(definition);
    std::vector<OpSlot> slots;
    uint32_t words = 0;
    for (const auto node : NodesOf(r, definition)) {
        if (const auto *op = r.try_get<const Op>(node)) {
            for (const auto &[name, type] : op->Literals) {
                slots.push_back({{node}, name, type, OpSlotKind::Literal, words});
                words += mx::Words(type);
            }
        }
    }
    if (slots.empty()) {
        if (held) r.remove<OpValueBlock>(definition);
        return;
    }
    if (held && held->Slots == slots) return;
    Reblock(r, definition, held, std::move(slots), words, [](size_t) { return std::span<const uint32_t>{}; });
}

void LayoutGraphValues(state::Registry &r, state::Entity graph) {
    if (r.all_of<Subgraph>(graph)) LayoutSubgraphValues(r, graph);
    else {
        const auto plan = Compile(r, graph);
        LayoutOpValues(r, graph, plan, LayoutOf(r, plan));
    }
}

std::span<const uint32_t> LiteralWords(const state::Registry &r, state::Entity node, std::string_view input, mx::Type type) {
    const auto &literals = r.get<const Op>(node).Literals;
    if (const auto literal = literals.find(input); literal == literals.end() || literal->second != type) return {};
    if (const auto *literals = r.Resources.find<BuiltinSubgraphLiterals>()) {
        const auto found = literals->Words.find(std::pair{node, std::string{input}});
        return found == literals->Words.end() ? std::span<const uint32_t>{} : std::span<const uint32_t>{found->second};
    }
    const auto *block = r.try_get<const OpValueBlock>(GraphOf(r, node));
    const auto *slot = block ? FindOpSlot(*block, std::span{&node, 1}, input, type, OpSlotKind::Literal) : nullptr;
    return slot ? r.Resources.get<const GpuBuffers>().OpValues.Get({block->Block.Offset + slot->Offset, mx::Words(type)}) : std::span<const uint32_t>{};
}

OpLiteralWords LiteralsOf(const state::Registry &r, state::Entity node) {
    OpLiteralWords words;
    for (const auto &[name, type] : r.get<const Op>(node).Literals) {
        const auto held = LiteralWords(r, node, name, type);
        words.emplace(name, std::pair{type, held.empty() ? std::vector<uint32_t>(mx::Words(type)) : std::vector<uint32_t>{std::from_range, held}});
    }
    return words;
}
void CopyLiterals(state::Registry &r, const state::Registry &from, const NodeCopies &copies) {
    for (const auto [original, copy] : copies.Items)
        if (r.all_of<Op>(copy)) WriteLiterals(r, copy, LiteralsOf(from, original));
}
void WriteLiterals(state::Registry &r, state::Entity node, const OpLiteralWords &words) {
    const auto &literals = r.get<const Op>(node).Literals;
    if (literals.empty()) return;
    const auto &block = r.get<const OpValueBlock>(GraphOf(r, node));
    auto &store = r.Resources.get<GpuBuffers>().OpValues;
    for (const auto &[name, type] : literals) {
        const auto written = words.find(name);
        if (written == words.end() || written->second.first != type) continue;
        const auto *slot = FindOpSlot(block, std::span{&node, 1}, name, type, OpSlotKind::Literal);
        Range range{block.Block.Offset + slot->Offset, mx::Words(type)};
        store.Update(range, std::span<const uint32_t>{written->second.second});
    }
}

// Sample only varying filters with a cached image.
bool ReadsAsImage(const state::Registry &r, const CookPlan &plan, const OpLayout &layout, uint32_t node, std::span<const uint32_t> unheld) {
    const auto &resolved = layout.Nodes[node];
    if (!resolved.Declaration || IsHeld(resolved.Outputs.front())) return false;
    const auto &definition = *DefinitionOf(OpOf(r, plan, node).Node);
    return definition.Filter && NodeSockets(plan, node)[definition.Inputs].Varies && !std::ranges::contains(unheld, node);
}
uint32_t FirstTexcoord(const state::Registry &r, const CookPlan &plan, const std::vector<bool> &read) {
    const auto texcoord = std::ranges::find_if(plan.Order, [&](uint32_t n) { return read[n] && IsOp(plan, n) && OpOf(r, plan, n).Node == "texcoord"; });
    return texcoord == plan.Order.end() ? NoNode : *texcoord;
}
// Trace required outputs through non-image inputs and include only the first UV node for a sampled filter.
void MarkRead(const state::Registry &r, const CookPlan &plan, const OpLayout &layout, std::span<const uint32_t> outputs, std::vector<bool> &read, std::span<const uint32_t> unheld) {
    for (std::vector<uint32_t> stack{std::from_range, outputs}; !stack.empty();) {
        const auto n = stack.back();
        stack.pop_back();
        if (read[n]) continue;
        read[n] = true;
        if (ReadsAsImage(r, plan, layout, n, unheld)) {
            std::vector<bool> input(plan.Nodes.size());
            MarkRead(r, plan, layout, std::array{plan.Inputs[plan.InputFirst[n]].FromNode}, input, unheld);
            if (const auto texcoord = FirstTexcoord(r, plan, input); texcoord != NoNode) stack.push_back(texcoord);
            continue;
        }
        const auto sockets = NodeSockets(plan, n);
        for (uint16_t s = 0; s < InputsOf(plan, n); ++s) {
            const auto from = plan.Inputs[plan.InputFirst[n] + s].FromNode;
            if (IsInlineOp(r, plan, from) && sockets[s].Types != TypeBit(DataType::Image)) stack.push_back(from);
        }
    }
}

static std::optional<uint32_t> CoordinateSet(const state::Registry &r, const CookPlan &plan, const OpLayout &layout, auto &&nodes) {
    const auto &lib = mx::Libraries();
    std::optional<uint32_t> set;
    bool defaults = false;
    for (const auto n : nodes) {
        if (!IsOp(plan, n)) continue;
        const auto &op = OpOf(r, plan, n);
        const auto &definition = *DefinitionOf(op.Node);
        const auto unset = [&](std::string_view name) {
            const auto &link = plan.Inputs[plan.InputFirst[n] + *InputSocket(definition, name)];
            return link.FromNode == NoNode && !link.Constant && !op.Literals.contains(name);
        };
        if (op.Node == "texcoord") {
            const auto &link = plan.Inputs[plan.InputFirst[n] + *InputSocket(definition, "index")];
            // Linked indices resolve at cook time.
            if (link.FromNode != NoNode) return {};
            const auto index = link.Constant ? link.Constant->Words[0] : unset("index") ? 0u :
                                                                                          LiteralWords(Authored(r, plan.Nodes[n]), plan.Nodes[n].Entity, "index", mx::Type::Integer)[0];
            if (set && *set != index) return {};
            set = index;
        } else if (const auto declaration = layout.Nodes[n].Declaration) {
            for (const auto &port : lib.Declarations[*declaration].Inputs) defaults |= port.DefaultGeomProp && lib.Declarations[lib.GeomProps[*port.DefaultGeomProp].Declaration].Node == "texcoord" && unset(port.Name);
        }
    }
    if (defaults && set.value_or(0u)) return {};
    return set.value_or(0u);
}

std::optional<uint32_t> GridSet(const state::Registry &r, const CookPlan &plan, const OpLayout &layout, const OpGraph &graph) {
    return CoordinateSet(r, plan, layout, graph.Nodes);
}

bool ReadsOneCoordinateSet(const state::Registry &r, const CookPlan &plan, const OpLayout &layout, uint32_t node, std::span<const uint32_t> unheld) {
    std::vector<bool> input(plan.Nodes.size());
    MarkRead(r, plan, layout, std::array{plan.Inputs[plan.InputFirst[node]].FromNode}, input, unheld);
    return CoordinateSet(r, plan, layout, plan.Order | std::views::filter([&](uint32_t n) { return input[n]; })).has_value();
}

OpGraph OpGraphOf(const state::Registry &r, const CookPlan &plan, const OpLayout &layout, std::span<const std::pair<uint32_t, uint16_t>> outputs, std::span<const uint32_t> unheld) {
    std::vector<bool> read(plan.Nodes.size());
    MarkRead(r, plan, layout, std::vector<uint32_t>{std::from_range, outputs | std::views::keys}, read, unheld);
    OpGraph graph;
    std::vector<uint32_t> index(plan.Nodes.size(), NoNode);
    for (const auto n : plan.Order) {
        if (!read[n]) continue;
        const auto &op = OpOf(r, plan, n);
        const auto *definition = DefinitionOf(op.Node);
        const auto &resolved = layout.Nodes[n];
        ops::Node node{.Output = op.Output};
        if (resolved.Declaration) node.Op = *resolved.Declaration;
        else node.Op = op.Node;
        // Sample at the first input UV node or pass through uniform and `unheld` inputs.
        const auto output_type = resolved.Outputs.empty() ? mx::Type::MultiOutput : resolved.Outputs.front();
        const bool filter = definition->Filter && resolved.Declaration && !IsHeld(output_type);
        const bool image = ReadsAsImage(r, plan, layout, n, unheld);
        if (image) {
            node = ImageLookup(output_type, uint32_t(graph.Images.size()));
            graph.Images.push_back({.From = n, .Socket = definition->Inputs});
            std::vector<bool> input(plan.Nodes.size());
            MarkRead(r, plan, layout, std::array{plan.Inputs[plan.InputFirst[n]].FromNode}, input, unheld);
            if (const auto texcoord = FirstTexcoord(r, plan, input); texcoord != NoNode) node.Inputs.push_back({"texcoord", ops::Link{index[texcoord], 0u}});
        } else if (filter) {
            node.Op = std::string{"dot"};
        }
        const auto first = std::ranges::lower_bound(layout.Slots, resolved.Values, {}, &OpLayout::Slot::Offset);
        const auto slots = std::ranges::subrange{first, std::ranges::find_if(first, layout.Slots.end(), [&](const OpLayout::Slot &slot) { return slot.Node != n; })};
        // Use `read` for the default slot instead of the value.
        const auto slot_of = [&](std::string_view input, bool read) {
            const auto slot = std::ranges::find_if(slots, [&](const OpLayout::Slot &slot) { return slot.Input == input && (slot.Kind == OpSlotKind::Read) == read; });
            return slot == slots.end() ? nullptr : &*slot;
        };
        for (uint16_t s = 0; s < (image ? 0u : filter ? 1u :
                                                        definition->Inputs);
             ++s) {
            const auto &link = plan.Inputs[plan.InputFirst[n] + s];
            const std::string name{filter ? "in" : definition->Sockets[s].Name};
            if (definition->Sockets[s].Types == TypeBit(DataType::Image)) {
                auto &source = graph.Images.emplace_back();
                if (link.FromNode != NoNode) source = {.From = link.FromNode, .Socket = link.FromSocket};
                else if (const auto *read = ImageInputOf(r, op, name)) source.Read = *read;
                const auto owner = plan.Nodes[n].Entity;
                if (link.FromNode == NoNode && !plan.Nodes[n].InBuiltinSubgraph && IndirectImage(r, owner, op)) {
                    source.Frame = FrameInput(owner, op, s);
                    if (const auto *slot = slot_of("frameoffset", false)) {
                        const auto offset = slot->Source(r, plan);
                        if (offset.FromNode != state::Null) {
                            source.Frame.Offset = offset.FromNode;
                            source.Frame.OffsetSocket = offset.FromSocket;
                        }
                    }
                }
                node.Inputs.push_back({name, ops::Image{uint32_t(graph.Images.size() - 1), r.all_of<Udim>(source.Read.ImageEntity), source.Frame.Owner != state::Null}});
                continue;
            }
            if (link.FromNode != NoNode) {
                if (IsInlineOp(r, plan, link.FromNode)) {
                    const auto port = layout.Nodes[link.FromNode].Ports.empty() ? 0u : layout.Nodes[link.FromNode].Ports[link.FromSocket - DefinitionOf(OpOf(r, plan, link.FromNode).Node)->Inputs];
                    node.Inputs.push_back({name, ops::Link{index[link.FromNode], port}});
                    continue;
                }
                const auto type = OutputType(r, plan, layout, link.FromNode, link.FromSocket);
                if (!type) continue;
                // The Read slot supplies a stored field's default.
                node.Inputs.push_back({name, ops::Link{uint32_t(graph.Graph.Nodes.size()), 0u}});
                graph.Reads.push_back({uint32_t(graph.Graph.Nodes.size()), link.FromNode, link.FromSocket});
                auto &read = graph.Graph.Nodes.emplace_back(ops::Node{.Op = std::string{"geompropvalue"}, .Output = *type, .Inputs = {{"geomprop", ops::Literal{mx::Type::String, std::string{}}}}});
                if (const auto *slot = slot_of(name, true)) read.Inputs.push_back({"default", ops::Word{slot->Type, slot->Offset}});
                graph.Nodes.push_back(n);
            } else if (const auto literal = op.Literals.find(name); link.Constant || literal != op.Literals.end()) {
                const auto type = link.Constant ? ValueTypeOf(link.Constant->Type) : literal->second;
                const auto *slot = slot_of(name, false);
                // Unresolved nodes lack constant slots and produce a program fault.
                node.Inputs.push_back({name, slot ? ops::Source{ops::Word{type, slot->Offset}} : ops::Literal{type, std::vector<uint32_t>(mx::Words(type))}});
            }
        }
        // Ignore filter text when sampling its output.
        if (!filter) {
            for (const auto &[name, text] : op.Texts)
                if (const auto type = TextType(*definition, name); type && name != "sourceColorSpace") {
                    const auto *linked = op.Shared.empty() ? nullptr : TextInputOf(r, op, name);
                    node.Inputs.push_back({name, ops::Literal{*type, linked ? *linked : text}});
                }
        }
        index[n] = uint32_t(graph.Graph.Nodes.size());
        graph.Graph.Nodes.push_back(std::move(node));
        graph.Nodes.push_back(n);
    }
    for (const auto [n, socket] : outputs) {
        const auto &resolved = layout.Nodes[n];
        const auto output = socket - DefinitionOf(OpOf(r, plan, n).Node)->Inputs;
        graph.Graph.Outputs.push_back({index[n], resolved.Ports.empty() ? 0u : resolved.Ports[output]});
    }
    graph.Base = Rebase(graph.Graph);
    return graph;
}

void KeepFaults(state::Registry &r, const CookPlan &plan, const OpGraph &graph, std::span<const ops::NodeFault> faults) {
    for (const auto &[node, fault] : faults) Keep(r, PathOf(plan, graph.Nodes[node]), NodeError{FaultOf(fault)});
}

OpImageTexture ImageTextureOf(MTL::Texture *texture) { return {texture->gpuResourceID()._impl}; }
SocketLink ChoiceSource(const Op &op, state::Entity owner, std::string_view name, uint16_t socket) {
    const auto linked = op.Shared.find(name);
    return linked == op.Shared.end() ? SocketLink{owner, socket} : linked->second;
}
std::string_view ChoiceName(const Op &op, uint16_t socket) {
    const auto &definition = *DefinitionOf(op.Node);
    return socket < definition.Inputs ? definition.Sockets[socket].Name : definition.Texts[socket - definition.Inputs].first;
}
static const auto *ChoiceOf(const state::Registry &r, const Op &op, std::string_view name, auto field) {
    const auto *source = &op;
    if (const auto link = op.Shared.find(name); link != op.Shared.end()) {
        source = &r.get<const Op>(link->second.FromNode);
        name = ChoiceName(*source, link->second.FromSocket);
    }
    const auto &values = source->*field;
    const auto found = values.find(name);
    return found == values.end() ? nullptr : &found->second;
}
const ImageRead *ImageInputOf(const state::Registry &r, const Op &op, std::string_view name) { return ChoiceOf(r, op, name, &Op::Images); }
const std::string *TextInputOf(const state::Registry &r, const Op &op, std::string_view name) { return ChoiceOf(r, op, name, &Op::Texts); }

// If the source leaves the graph, keep its current value and keys on each surviving reader.
void DetachChoices(state::Registry &r, state::Entity e, const std::function<bool(state::Entity)> &removed) {
    const auto *op = r.try_get<const Op>(e);
    if (!op || std::ranges::none_of(op->Shared, [&](auto &item) { return removed(item.second.FromNode); })) return;
    const auto &definition = *DefinitionOf(op->Node);
    r.patch<Op>(e, [&](Op &edited) {
        std::erase_if(edited.Shared, [&](const auto &item) {
            const auto &[name, link] = item;
            if (!removed(link.FromNode)) return false;
            if (auto read = ImageInputOf(r, edited, name)) edited.Images[name] = *read;
            if (auto text = TextInputOf(r, edited, name)) edited.Texts[name] = *text;
            if (const auto *clips = r.try_get<const AnimationClips>(link.FromNode))
                for (const auto &clip : clips->Clips)
                    for (const auto &channel : clip.Channels)
                        if (channel.Target.Offset == link.FromSocket && channel.Target.Discrete())
                            r.get_or_emplace<AnimationClips>(e).Ensure(clip.Animation).Channels.emplace_back(channel).Target.Offset = *ChoiceSocket(definition, name);
            return true;
        });
    });
    if (r.all_of<AnimationClips>(e)) r.patch<AnimationClips>(e);
}
bool IndirectImage(const state::Registry &r, state::Entity e, const Op &op) {
    if (!op.Shared.empty() || op.Texts.contains("sourceColorSpace")) return true;
    if (const auto *clips = r.try_get<const AnimationClips>(e))
        for (const auto &clip : clips->Clips)
            for (const auto &ch : clip.Channels)
                if (ch.Target.Discrete()) return true;
    if (auto layer = op.Texts.find("layer"); layer != op.Texts.end() && !layer->second.empty()) return true;
    for (const auto &[_, read] : op.Images)
        if (const auto *image = r.try_get<const Image>(read.ImageEntity))
            if (const auto *file = std::get_if<std::string>(&image->Source); file && (image->Slot == InvalidSlot || IsSequence(*file))) return true;
    return false;
}
ImageInput FrameInput(state::Entity e, const Op &op, uint16_t socket) {
    ImageInput input{e, socket};
    if (auto offset = InputSocket(*DefinitionOf(op.Node), "frameoffset"); offset && op.Literals.contains("frameoffset")) {
        input.Offset = e;
        input.OffsetSocket = *offset;
    }
    return input;
}
ImageReader::ImageReader(const state::Registry &r, ImageInput input, std::optional<double> seconds)
    : R{r}, Input{input}, Seconds{seconds}, Operation{r.get<const Op>(input.Owner)} {}
const ImageRead *ImageReader::Image() const {
    if (Seconds)
        if (auto *channel = InputChannel(R, {Input.Owner, Input.Socket})) return std::get_if<ImageRead>(&channel->Choice(Seconds));
    return ImageInputOf(R, Operation, ChoiceName(Operation, Input.Socket));
}
std::string_view ImageReader::Text(std::string_view name, std::string_view fallback) const {
    if (Seconds)
        if (auto *channel = ChoiceChannel(R, Input.Owner, Operation, name)) return std::get<std::string>(channel->Choice(Seconds));
    if (const auto *value = TextInputOf(R, Operation, name)) return *value;
    return fallback;
}
int ImageReader::Offset() const {
    if (Input.Offset == state::Null) return 0;
    if (Seconds)
        if (auto *channel = InputChannel(R, {Input.Offset, Input.OffsetSocket})) return int(animation::SampleDouble(*channel, Seconds));
    const auto words = SocketWords(R, Input.Offset, Input.OffsetSocket);
    return words.empty() ? 0 : int32_t(words.front());
}
std::optional<int64_t> ImageReader::Member(double frame) const {
    return ImageFrame(frame, Offset(), Text("framerange"), Text("frameendaction"));
}
bool ImageReader::Animated() const {
    for (const auto &ch : ChannelsOf(animation::ActiveClip(R, Input.Owner)))
        if (ch.Target.Discrete()) return true;
    for (const auto &[_, source] : Operation.Shared)
        if (InputChannel(R, source)) return true;
    return UsesSequence();
}
bool ImageReader::UsesSequence() const {
    const auto sequence = [&](const ImageRead &read) {
        const auto *image = R.try_get<const ::Image>(read.ImageEntity);
        const auto *path = image ? std::get_if<std::string>(&image->Source) : nullptr;
        return path && IsSequence(*path);
    };
    if (const auto *files = InputChannel(R, {Input.Owner, Input.Socket}))
        return std::ranges::any_of(files->Choices(), [&](const auto &choice) { return sequence(std::get<ImageRead>(choice)); });
    const auto *read = Image();
    return read && sequence(*read);
}
ImageValue DocumentImage(const state::Registry &r, const OpImage &source) {
    const auto &store = r.Resources.get<const TextureStore>();
    if (source.Frame.Owner != state::Null) {
        const auto current = store.Inputs.find(source.Frame);
        if (current == store.Inputs.end()) return NoImage;
        const auto &f = *current->second;
        return {{f.Address()}, f.Extent.Width, f.Extent.Height, 4};
    }
    const auto &read = source.Read;
    if (const auto it = store.TileAddresses.find({read.ImageEntity, read.Srgb}); it != store.TileAddresses.end()) return {{it->second}, 0u, 0u, 4u};
    auto *texture = TextureOf(store, read);
    return texture ? ImageValue{ImageTextureOf(texture), uint32_t(texture->width()), uint32_t(texture->height()), 4u} : NoImage;
}
ops::Node ImageLookup(mx::Type type, uint32_t image) {
    return {
        .Op = *mx::FindDeclaration(mx::Libraries(), "image", {}, type),
        .Inputs = {
            {"file", ops::Image{image}},
            {"default", ops::Literal{type, std::vector<uint32_t>(mx::Words(type))}},
            {"uaddressmode", ops::Literal{mx::Type::String, std::string{"clamp"}}},
            {"vaddressmode", ops::Literal{mx::Type::String, std::string{"clamp"}}},
            {"frameoffset", ops::Literal{mx::Type::Integer, std::vector<uint32_t>{0u}}},
        },
    };
}

uint32_t Rebase(ops::Graph &graph) {
    std::optional<uint32_t> base;
    for (const auto &node : graph.Nodes) {
        for (const auto &input : node.Inputs)
            if (const auto *word = std::get_if<ops::Word>(&input.Source)) base = std::min(base.value_or(word->Offset), word->Offset);
    }
    for (auto &node : graph.Nodes) {
        for (auto &input : node.Inputs)
            if (auto *word = std::get_if<ops::Word>(&input.Source)) word->Offset -= *base;
    }
    return base.value_or(0u);
}

const AnimationChannel *InputChannel(const state::Registry &r, SocketLink source) {
    if (const auto *op = r.try_get<const Op>(source.FromNode); op && !op->Shared.empty())
        source = ChoiceSource(*op, source.FromNode, ChoiceName(*op, source.FromSocket), source.FromSocket);
    if (source.FromNode != state::Null)
        for (const auto &ch : ChannelsOf(animation::ActiveClip(r, source.FromNode)))
            if (ch.Target.Offset == source.FromSocket) return &ch;
    return nullptr;
}

const AnimationChannel *ChoiceChannel(const state::Registry &r, state::Entity e, const Op &op, std::string_view name) {
    const auto socket = ChoiceSocket(*DefinitionOf(op.Node), name);
    return socket ? InputChannel(r, {e, *socket}) : nullptr;
}
std::optional<uint16_t> ChoiceSocket(const OpDefinition &def, std::string_view name) {
    if (const auto s = InputSocket(def, name)) return s;
    for (uint16_t i = 0; i < def.Texts.size(); ++i)
        if (def.Texts[i].first == name) return def.Inputs + i;
    return {};
}
ChannelTarget InputTarget(uint16_t socket, mx::Type type) {
    if (type == mx::Type::String || type == mx::Type::Filename) return {state::Key<Op>(), socket, 0, type == mx::Type::String ? ValueKind::Text : ValueKind::Image};
    return {state::Key<Op>(), socket, uint16_t(mx::Words(type)), type == mx::Type::Boolean ? ValueKind::Bool : type == mx::Type::Integer ? ValueKind::Integer :
                                                                                                                                           ValueKind::Float};
}
ChannelTarget PortTarget(uint16_t port, DataType type) {
    auto target = InputTarget(port, ValueTypeOf(type));
    target.Component = state::Key<SubgraphInterface>();
    return target;
}

// Read from the owner's storage, including when several material programs use the same input.
std::span<const uint32_t> SocketWords(const state::Registry &r, state::Entity node, uint16_t socket, const ChannelTarget *expected) {
    if (const auto *op = r.try_get<const Op>(node)) {
        const auto &def = *DefinitionOf(op->Node);
        if (socket >= def.Inputs) return {};
        const auto name = std::string_view{def.Sockets[socket].Name};
        const auto it = op->Literals.find(name);
        if (it == op->Literals.end() || (expected && InputTarget(socket, it->second) != *expected)) return {};
        return LiteralWords(r, node, name, it->second);
    }
    const auto *v = PortLiteral(r, node, socket);
    if (!v || (expected && PortTarget(socket, v->Type) != *expected)) return {};
    return std::span{v->Words}.first(mx::Words(ValueTypeOf(v->Type)));
}

// Keep compatible inputs by name when replacing an operator.
static void RemapKeys(state::Registry &r, state::Entity node, auto remap) {
    if (auto *clips = r.try_edit<AnimationClips>(node))
        animation::EraseChannels(r, node, *clips, [&](auto &channel) {
            auto &t = channel.Target;
            if (t.Component != state::Key<Op>() && t.Component != state::Key<SubgraphInterface>()) return false;
            const auto to = remap(t);
            if (!to) return true;
            t.Offset = *to;
            return false;
        });
}
void RemoveInputKeys(state::Registry &r, state::Entity node, uint16_t input) {
    RemapKeys(r, node, [&](const ChannelTarget &t) { return t.Offset == input ? std::nullopt : std::optional{t.Offset}; });
}

void WriteOpLiteral(state::Registry &r, state::Entity node, std::string_view input, mx::Type type, std::span<const uint32_t> words) {
    if (auto *literals = r.Resources.find<BuiltinSubgraphLiterals>()) {
        r.patch<Op>(node, [&](Op &op) { op.Literals.insert_or_assign(std::string{input}, type); });
        literals->Words.insert_or_assign(std::pair{node, std::string{input}}, std::vector<uint32_t>{std::from_range, words});
        return;
    }
    const auto graph = GraphOf(r, node);
    const auto &op = r.get<const Op>(node);
    const auto socket = *InputSocket(*DefinitionOf(op.Node), input);
    const auto literal = op.Literals.find(input);
    const bool held = literal != op.Literals.end() && literal->second == type;
    const auto *block = r.try_get<const OpValueBlock>(graph);
    const auto *slot = held && block ? FindOpSlot(*block, std::span{&node, 1}, input, type, OpSlotKind::Literal) : nullptr;
    if (!slot) {
        if (!held && literal != op.Literals.end()) RemoveInputKeys(r, node, socket);
        if (!held) r.patch<Op>(node, [&](Op &op) { op.Literals.insert_or_assign(std::string{input}, type); });
        LayoutGraphValues(r, graph);
        block = &r.get<const OpValueBlock>(graph);
        slot = FindOpSlot(*block, std::span{&node, 1}, input, type, OpSlotKind::Literal);
    }
    auto &store = r.Resources.get<GpuBuffers>().OpValues;
    Range range{block->Block.Offset + slot->Offset, uint32_t(words.size())};
    store.Update(range, words);
    NoteOpInput(r, node, socket);
}

void NoteOpInput(state::Registry &r, state::Entity node, uint16_t socket) {
    const auto graph = GraphOf(r, node);
    if (r.all_of<MaterialGraph>(graph)) return NoteMaterialValues(r, node, socket);
    if (r.all_of<Subgraph>(graph)) NoteSharedInput(r, node, socket);
    InvalidateNode(r, node);
}
} // namespace graph

namespace action::nodes {
using namespace graph;
namespace {
// Disconnect incompatible varying outputs at the innermost common graph only when every occurrence fails.
// Report isolated failures per occurrence and use the definition's plan for unused subgraphs.
void DropFieldLinks(state::Registry &r, state::Entity graph) {
    auto owners = MeshesUsing(r, graph);
    if (owners.empty()) owners.push_back(graph);
    const auto plans = owners | std::views::transform([&](state::Entity owner) { return Plan(r, owner); }) | std::ranges::to<std::vector>();
    std::vector<std::tuple<state::Entity, uint16_t, size_t, uint32_t>> failing;
    for (size_t p = 0; p < plans.size(); ++p) {
        const auto &plan = plans[p];
        const auto ancestors = [&](uint32_t n) {
            std::vector<uint32_t> enclosing;
            for (auto parent = plan.Nodes[n].Parent; parent != NoNode; parent = plan.Nodes[parent].Parent) enclosing.push_back(parent);
            return enclosing;
        };
        for (uint32_t n = 0; n < plan.Nodes.size(); ++n) {
            if (plan.Nodes[n].Kind == KindOf<SubgraphNode>) continue;
            for (uint16_t slot = 0; slot < InputsOf(plan, n); ++slot) {
                const auto link = plan.Inputs[plan.InputFirst[n] + slot];
                if (link.FromNode == NoNode || plan.Nodes[link.FromNode].Kind != KindOf<Op>) continue;
                if (Links(NodeSockets(plan, link.FromNode)[link.FromSocket], NodeSockets(plan, n)[SlotSocket(plan.Nodes[n].Kind, slot)])) continue;
                const auto source = ancestors(link.FromNode);
                auto enclosing = NoNode;
                for (const auto a : ancestors(n)) {
                    if (std::ranges::contains(source, a)) {
                        enclosing = a;
                        break;
                    }
                }
                auto node = n;
                auto held = slot;
                while (plan.Nodes[node].Parent != enclosing) {
                    held = InputOf(Authored(r, plan.Nodes[node]), plan.Nodes[node].Entity, held).FromSocket;
                    node = plan.Nodes[node].Parent;
                }
                if (!plan.Nodes[node].InBuiltinSubgraph) failing.emplace_back(plan.Nodes[node].Entity, held, p, node);
            }
        }
    }
    SortUnique(failing);
    std::vector<std::pair<state::Entity, uint16_t>> dropped;
    for (auto at = failing.begin(); at != failing.end();) {
        const auto [entity, slot, p, n] = *at;
        const auto end = std::ranges::find_if(at, failing.end(), [&](const auto &f) { return std::get<0>(f) != entity || std::get<1>(f) != slot; });
        const auto occurrences = std::ranges::fold_left(plans, size_t{0}, [&](size_t count, const CookPlan &plan) {
            return count + size_t(std::ranges::count_if(plan.Nodes, [&](const NodeRecord &node) { return !node.InBuiltinSubgraph && node.Entity == entity; }));
        });
        if (size_t(end - at) == occurrences) dropped.emplace_back(entity, slot);
        at = end;
    }
    // Remove links in reverse order to preserve earlier slot indices.
    for (const auto &[entity, slot] : dropped | std::views::reverse) SetInput(r, entity, slot, {});
}
} // namespace

void Apply(state::Registry &r, const SetOpInput &a) {
    const auto *op = r.try_get<const Op>(a.Node);
    if (!op) return Fail(r, "The node is not an op");
    const auto &definition = *DefinitionOf(op->Node);
    const auto socket = InputSocket(definition, a.Input);
    std::visit(
        overloaded{
            [&](const OpLiteral &literal) {
                const auto type = DataTypeOf(literal.Type);
                if (!socket || !type || !mx::Words(literal.Type) || !(definition.Sockets[*socket].Types & TypeBit(*type)) || literal.Words.size() != mx::Words(literal.Type)) return Fail(r, "Set the input to a literal of a type it takes");
                // Replace assigned textures with literals.
                if (op->Images.contains(a.Input)) r.patch<Op>(a.Node, [&](Op &edited) { edited.Images.erase(a.Input); });
                WriteOpLiteral(r, a.Node, a.Input, literal.Type, literal.Words);
            },
            [&](const std::string &text) {
                if (!TextType(definition, a.Input)) return Fail(r, "The op has no string or filename input of this name");
                const auto &lib = mx::Libraries();
                bool chooses = false, listed = false;
                for (const auto d : mx::NodeDeclarations(lib, op->Node)) {
                    const auto &ports = lib.Declarations[d].Inputs;
                    const auto port = std::ranges::find(ports, a.Input, &mx::Port::Name);
                    if (port == ports.end() || port->EnumNames.empty()) continue;
                    chooses = true;
                    listed |= std::ranges::contains(port->EnumNames, text);
                }
                if (chooses && !listed) return Fail(r, "Set the input to one of its choices");
                r.patch<Op>(a.Node, [&](Op &edited) { edited.Shared.erase(a.Input); edited.Texts.insert_or_assign(a.Input, text); });
            },
            [&](const ImageRead &read) {
                if (!socket || !(definition.Sockets[*socket].Types & TypeBit(DataType::Image))) return Fail(r, "The op has no image input of this name");
                if (read.ImageEntity != state::Null && (!r.valid(read.ImageEntity) || !IsDocumentImage(r, read.ImageEntity, !definition.Filter))) return Fail(r, "Choose an image of the document");
                r.patch<Op>(a.Node, [&](Op &edited) {
                    edited.Shared.erase(a.Input);
                    if (read.ImageEntity == state::Null) edited.Images.erase(a.Input);
                    else edited.Images.insert_or_assign(a.Input, read);
                });
            },
        },
        *a.Value
    );
}
void Apply(state::Registry &r, const SetOpOutputType &a) {
    const auto *op = r.try_get<const Op>(a.Node);
    if (!op) return Fail(r, "The node is not an op");
    const auto &definition = *DefinitionOf(op->Node);
    if (!definition.StoresOutput || !std::ranges::contains(definition.OutputTypes, a.Type)) return Fail(r, "The op's declarations have no output of this type");
    r.patch<Op>(a.Node, [&](Op &edited) { edited.Output = a.Type; });
    DropFieldLinks(r, GraphOf(r, a.Node));
}
void Apply(state::Registry &r, const ChangeOp &a) {
    const auto *op = r.try_get<const Op>(a.Node);
    const auto *definition = DefinitionOf(a.Op);
    if (!op) return Fail(r, "The node is not an op");
    if (!definition || definition->Sockets.size() == definition->Inputs) return Fail(r, "Name a MaterialX node with a value output");
    const auto *prior = DefinitionOf(op->Node);
    const auto graph = GraphOf(r, a.Node);
    for (const auto e : NodesOf(r, graph)) DetachChoices(r, e, [&](state::Entity source) { return source == a.Node; });
    const auto &lib = mx::Libraries();
    Op changed{.Node = a.Op};
    if (definition->StoresOutput) changed.Output = op->Output && std::ranges::contains(definition->OutputTypes, *op->Output) ? *op->Output : lib.Declarations[mx::NodeDeclarations(lib, a.Op).front()].Outputs.front().Type;
    for (const auto &[name, type] : op->Literals) {
        const auto socket = InputSocket(*definition, name);
        if (socket && definition->Sockets[*socket].Types & TypeBit(*DataTypeOf(type))) changed.Literals.emplace(name, type);
    }
    for (const auto &[name, text] : op->Texts)
        if (TextType(*definition, name)) changed.Texts.emplace(name, text);
    for (const auto &[name, read] : op->Images) {
        const auto socket = InputSocket(*definition, name);
        if (socket && (definition->Sockets[*socket].Types & TypeBit(DataType::Image)) && IsDocumentImage(r, read.ImageEntity, !definition->Filter)) changed.Images.emplace(name, read);
    }
    const auto prior_links = r.get<const NodeInputs>(a.Node).Links;
    std::vector<SocketLink> links(definition->Inputs);
    for (uint16_t s = 0; s < definition->Inputs; ++s) {
        const auto before = InputSocket(*prior, definition->Sockets[s].Name);
        const auto link = before ? prior_links[*before] : SocketLink{};
        if (link.FromNode != state::Null && Links(SocketOf(r, link.FromNode, link.FromSocket), definition->Sockets[s])) links[s] = link;
    }
    // Match outputs by name and drop unmatched links.
    const auto moved = [&](SocketLink link) -> std::optional<SocketLink> {
        if (link.FromNode != a.Node) return {};
        const std::string_view name{prior->Sockets[link.FromSocket].Name};
        for (uint16_t s = definition->Inputs; s < definition->Sockets.size(); ++s)
            if (definition->Sockets[s].Name == name) return SocketLink{a.Node, s};
        return SocketLink{};
    };
    RemapKeys(r, a.Node, [&](const ChannelTarget &target) -> std::optional<uint16_t> {
        const auto name = ChoiceName(*op, target.Offset);
        if (target.Kind == ValueKind::Text) return TextType(*definition, name) == mx::Type::String ? ChoiceSocket(*definition, name) : std::nullopt;
        const auto socket = InputSocket(*definition, name);
        const bool kept = target.Kind == ValueKind::Image ? socket && definition->Sockets[*socket].Types & TypeBit(DataType::Image) : changed.Literals.contains(name);
        return kept ? socket : std::nullopt;
    });
    r.replace<Op>(a.Node, std::move(changed));
    r.replace<NodeInputs>(a.Node, std::move(links));
    ForEachGraphInput(r, graph, [&](state::Entity node, uint16_t slot, SocketLink link) {
        if (const auto to = moved(link)) SetInput(r, node, slot, *to);
    });
    DropFieldLinks(r, graph);
}
} // namespace action::nodes
