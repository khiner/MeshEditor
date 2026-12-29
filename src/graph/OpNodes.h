#pragma once

#include "gpu/OpPoint.h"
#include "graph/Graph.h"
#include "ops/Compile.h"

struct ChannelTarget;
struct AnimationChannel;
namespace MTL {
class Texture;
} // namespace MTL

namespace graph {
// Return none for strings, filenames, shaders and materials.
std::optional<DataType> DataTypeOf(mx::Type);
mx::Type ValueTypeOf(DataType);
ChannelTarget InputTarget(uint16_t socket, mx::Type type);
ChannelTarget PortTarget(uint16_t port, DataType type);
SocketLink PortSource(const state::Registry &, const CookPlan &, const PortRead &);
const AnimationChannel *InputChannel(const state::Registry &, SocketLink);
std::span<const uint32_t> SocketWords(const state::Registry &, state::Entity, uint16_t, const ChannelTarget *expected = nullptr);
const NumericValue *PortLiteral(const state::Registry &, state::Entity, uint16_t port);
void SetParameterDefault(state::Registry &, state::Entity, uint16_t socket, NumericValue);
void SetInputText(state::Registry &, state::Entity, uint16_t socket, const std::string &);
void RemoveInputKeys(state::Registry &, state::Entity, uint16_t input);

// Derive domains from one or two inputs, the selection or a fixed domain.
enum class StoredDomainRule { Text,
                              SourceTarget,
                              Selection,
                              Vertex,
                              Edge };
enum class StoredJob { Selection,
                       Curvature,
                       Boundary,
                       Convert,
                       Adjacent,
                       Components };
struct StoredOp {
    std::string_view Node;
    StoredDomainRule Domains;
    StoredJob Job;
    FieldAdjacency Adjacency{FieldAdjacency::Domain};
};
const StoredOp *StoredOpOf(std::string_view node);

struct OpDefinition {
    std::vector<Socket> Sockets; // Union input types across declarations before appending outputs
    uint16_t Inputs{};
    std::vector<bool> ReadsUnset; // Default geometric property per input socket
    std::vector<std::pair<std::string_view, mx::Type>> Texts;
    bool Source{}; // Depends on evaluation point
    bool ReadsFrame{}, ReadsTime{}; // Depends on frame or time
    ops::Domains Domains{}; // Union of supported domains
    bool StoresOutput{}; // Same inputs with different output types
    std::vector<mx::Type> OutputTypes; // Unique output types in declaration order for single-output declarations
    bool Stored{}; // Read and write entire fields
    bool Filter{}; // Filter an image or a sampled UV field into a new image, or make an image or text with a model or the system
};
const OpDefinition *DefinitionOf(std::string_view node);
// Make an op with the node's first output type or return why it cannot. Make texcoord a read of the first UV map by name.
std::expected<Op, const char *> MakeOp(std::string_view node);
std::optional<uint16_t> ChoiceSocket(const OpDefinition &, std::string_view name);
std::optional<uint16_t> InputSocket(const OpDefinition &, std::string_view name);
// Exclude stored-field ops and sample filter images.
bool IsInlineOp(const state::Registry &, const CookPlan &, uint32_t node);
const Op &OpOf(const state::Registry &, const CookPlan &, uint32_t node);
bool IsStoredOp(const state::Registry &, const CookPlan &, uint32_t node);
// Run image filters between programs.
bool IsFilterOp(const state::Registry &, const CookPlan &, uint32_t node);
bool IsModelOp(std::string_view node);
// The model runs on another thread, and a posted action sets its result.
bool TakesModelResult(std::string_view node);
// Use the declaration default for unset text.
std::string_view TextOf(const Op &, std::string_view input, uint32_t declaration);

enum class OpInput : uint8_t { Unset,
                               Single,
                               Varying };
// Query `input(s)` for each input socket.
// Fields, evaluation points, implicit geometric properties and varying links produce varying outputs.
bool OpVaries(const OpDefinition &definition, const Op &op, auto &&input) {
    if (definition.Stored || definition.Source) return true;
    for (uint16_t s = 0; s < definition.Inputs; ++s) {
        const auto link = input(s);
        if (link == OpInput::Varying || (link == OpInput::Unset && definition.ReadsUnset[s] && !op.Literals.contains(std::string_view{definition.Sockets[s].Name}))) return true;
    }
    return false;
}
bool OpVaries(const state::Registry &, state::Entity node);

// Share resolved declarations and value layouts across plans of the same shape.
struct OpLayout {
    struct Node {
        std::optional<uint32_t> Declaration; // Empty for faults, their dependents and cycles
        std::vector<mx::Type> Outputs; // Declaration output by matching socket name
        std::vector<uint32_t> Ports; // Declaration index per output socket, or NoNode
        uint32_t Values{}; // Offset of first slot in words
    };
    struct Slot {
        uint32_t Node;
        std::string Input;
        mx::Type Type;
        OpSlotKind Kind;
        uint32_t Offset; // In words from the block's start
        std::optional<uint16_t> Socket; // Empty for field defaults
        SocketLink Source(const state::Registry &, const CookPlan &) const;
        std::span<const uint32_t> Values(const state::Registry &, const CookPlan &) const;
    };
    std::vector<Node> Nodes; // By plan node
    std::vector<Slot> Slots; // By offset
    uint32_t Words{};
};
OpLayout LayoutOf(const state::Registry &, const CookPlan &);
// Return none for faults and outputs without a numeric, matrix or image value.
std::optional<mx::Type> OutputType(const state::Registry &, const CookPlan &, const OpLayout &, uint32_t node, uint16_t socket);

const OpSlot *FindOpSlot(const OpValueBlock &, std::span<const state::Entity> node, std::string_view input, mx::Type, OpSlotKind);
// Rebuild the layout when adding a literal or changing its type.
// Propagate definition literals to each occurrence and reevaluate affected meshes.
// Write built-in literals to their registry's literal store.
void WriteOpLiteral(state::Registry &, state::Entity node, std::string_view input, mx::Type, std::span<const uint32_t> words);
void NoteOpInput(state::Registry &, state::Entity node, uint16_t socket);
// Return the literal words from the graph or built-in store, or an empty span for a missing or mismatched literal.
std::span<const uint32_t> LiteralWords(const state::Registry &, state::Entity node, std::string_view input, mx::Type);
// Preserve explicit literals and update only changed words on unchanged layouts.
void LayoutOpValues(state::Registry &, state::Entity mesh_entity, const CookPlan &, const OpLayout &);
// Reserve one slot per explicit literal and preserve its value.
void LayoutSubgraphValues(state::Registry &, state::Entity definition);
void LayoutGraphValues(state::Registry &, state::Entity graph);
// Index literal types and words by input name.
using OpLiteralWords = std::map<std::string, std::pair<mx::Type, std::vector<uint32_t>>, std::less<>>;
OpLiteralWords LiteralsOf(const state::Registry &, state::Entity node);
// Restore literals with matching types only.
void WriteLiterals(state::Registry &, state::Entity node, const OpLiteralWords &);
void CopyLiterals(state::Registry &, const state::Registry &from, const NodeCopies &);

// Read a stored field from a non-op node or a stored-field op.
struct OpRead {
    uint32_t Node;
    uint32_t From; // Field producer in the plan
    uint16_t Socket;
};
// Read an image output or a document image, if available.
struct OpImage {
    uint32_t From{NoNode}; // Image producer in the plan
    uint16_t Socket{};
    ImageRead Read{};
    ImageInput Frame{};
};
struct ImageValue {
    OpImageTexture Texture;
    uint32_t Width, Height, Components;
    float FieldOfView{}; // Vertical, in radians, of the whole image as a photo, or zero if unknown
};
inline constexpr ImageValue NoImage{{}, 0u, 0u, 0u};
OpImageTexture ImageTextureOf(MTL::Texture *);
// A filter op that outputs images or text
bool HoldsOutputs(const OpLayout &, uint32_t node);
// Document images supply four components.
ImageValue DocumentImage(const state::Registry &, const OpImage &);
std::string_view ChoiceName(const Op &, uint16_t socket);
const AnimationChannel *ChoiceChannel(const state::Registry &, state::Entity, const Op &, std::string_view);
SocketLink ChoiceSource(const Op &, state::Entity, std::string_view, uint16_t);
const ImageRead *ImageInputOf(const state::Registry &, const Op &, std::string_view);
const std::string *TextInputOf(const state::Registry &, const Op &, std::string_view);
void DetachChoices(state::Registry &, state::Entity, const std::function<bool(state::Entity)> &);
bool IndirectImage(const state::Registry &, state::Entity, const Op &);
ImageInput FrameInput(state::Entity, const Op &, uint16_t socket);

// A live read includes unkeyed edits. Supply seconds to sample the same reader off the playhead.
struct ImageReader {
    const state::Registry &R;
    ImageInput Input;
    std::optional<double> Seconds{};
    const Op &Operation;
    ImageReader(const state::Registry &, ImageInput, std::optional<double> seconds = {});
    const ImageRead *Image() const;
    std::string_view Text(std::string_view name, std::string_view fallback = {}) const;
    int Offset() const;
    std::optional<int64_t> Member(double frame) const;
    bool UsesSequence() const;
    bool Animated() const;
};
// Clamp samples to image edges and return zero for missing images.
ops::Node ImageLookup(mx::Type, uint32_t image);

// Use offsets relative to Base to share programs across matching layouts.
struct OpGraph {
    ops::Graph Graph;
    std::vector<uint32_t> Nodes; // Field reads map to their consuming op
    std::vector<OpRead> Reads;
    std::vector<OpImage> Images;
    uint32_t Base{};
};
// Return dependencies in plan order with unnamed field reads for the caller to name.
// Use input values directly for filters in `unheld`.
OpGraph OpGraphOf(const state::Registry &, const CookPlan &, const OpLayout &, std::span<const std::pair<uint32_t, uint16_t>> outputs, std::span<const uint32_t> unheld);
void KeepFaults(state::Registry &, const CookPlan &, const OpGraph &, std::span<const ops::NodeFault>);
// Rebase graph values for program sharing and return the first word offset.
uint32_t Rebase(ops::Graph &);
} // namespace graph
