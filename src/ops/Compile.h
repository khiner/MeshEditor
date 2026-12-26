#pragma once

#include "gpu/AttributeField.h"
#include "materialx/Library.h"

namespace ops {
// Texel weights triangle corners over a mesh UV layout and Uv supplies unit-square coordinates for every texture coordinate without mesh fields.
// Surface weights object-space corners at raster or ray hits without stored fields.
// Voxel reads named grids at a voxel's center in object space.
enum class Domain : uint8_t {
    Point,
    Vertex,
    Edge,
    Face,
    Corner,
    Texel,
    Uv,
    Surface,
    Voxel,
};
using Domains = uint16_t; // A bit per domain
constexpr Domains DomainBit(Domain domain) { return Domains(1u << uint32_t(domain)); }
inline constexpr Domains AllDomains{0b111111111};
inline constexpr Domains MeshDomains = DomainBit(Domain::Vertex) | DomainBit(Domain::Edge) | DomainBit(Domain::Face) | DomainBit(Domain::Corner);
// Use neighboring points along each axis for filtering and derivatives.
constexpr bool Differentiable(Domain domain) { return domain == Domain::Texel || domain == Domain::Uv || domain == Domain::Surface; }
constexpr bool ReadsFields(Domain domain) { return domain != Domain::Point && domain != Domain::Uv && domain != Domain::Surface && domain != Domain::Voxel; }
constexpr bool Weighted(Domain domain) { return domain == Domain::Texel || domain == Domain::Surface; }
constexpr Domain StoringDomain(Domain domain) { return Weighted(domain) ? Domain::Corner : domain; }

struct Literal {
    mx::Type Type;
    mx::Value Value;
    uint32_t Binding{~0u}; // A named attribute selected by a graph input
    bool operator==(const Literal &) const = default;
};
// Offset counts words from the value block's start.
struct Word {
    mx::Type Type;
    uint32_t Offset;
    bool operator==(const Word &) const = default;
};
struct Link {
    uint32_t Node, Output;
    bool operator==(const Link &) const = default;
};
struct Image {
    uint32_t Slot;
    bool Tiled{}, Dynamic{};
    bool operator==(const Image &) const = default;
};
using Source = std::variant<Literal, Word, Link, Image>;
struct Input {
    std::string Name;
    ops::Source Source;
    bool operator==(const Input &) const = default;
};
// Resolve named ops by input type and optional output type or specify the declaration directly.
// Use geometric properties before declaration defaults for omitted inputs.
struct Node {
    std::variant<std::string, uint32_t> Op;
    std::optional<mx::Type> Output; // Required when input types leave output ambiguous
    std::vector<Input> Inputs;
    bool operator==(const Node &) const = default;
};
// Surface programs can consume intermediate numeric results locally and store only the
// compiled coefficients that the integrators need at the hit.
struct SurfaceCode {
    uint32_t FirstLocal{}, Needs{};
    std::string Body;
    std::vector<std::pair<mx::Type, std::string>> Results;
    bool operator==(const SurfaceCode &) const = default;
};
// Each node links only to nodes before it.
struct Graph {
    std::vector<Node> Nodes;
    std::vector<Link> Outputs;
    std::optional<SurfaceCode> Surface;
    bool ThreadOutput{}; // A geometry pass consumes surface values in the calling thread.
    bool operator==(const Graph &) const = default;
};

// Record one optional conversion per input in input order.
struct Resolution {
    uint32_t Declaration;
    std::vector<std::optional<uint32_t>> Conversions;
};
// Match the requested output and minimize input conversions, breaking ties in declaration order.
std::optional<Resolution> Resolve(const mx::Library &, std::string_view node, std::span<const mx::TypedInput> inputs, std::optional<mx::Type> output = {});

// Include corners for native values stored on exactly one of vertices and faces.
// Include Uv for texture coordinates and Surface for interpolated values.
Domains Availability(const mx::Library &, uint32_t declaration);
Domains StoredDomains(const mx::Library &, uint32_t declaration);
// Read vertex or face values through a corner or a weighted point's corners.
constexpr bool Through(Domain from, Domain to) { return (to == Domain::Corner || Weighted(to)) && (from == Domain::Vertex || from == Domain::Face); }
// Use any for Boolean reductions toward bounding vertices or edges and all in other directions.
// Average non-Boolean values.
DomainReduction DefaultReduction(AttributeType, Domain from, Domain to);

enum class Fault : uint8_t {
    Unresolved, // Incompatible inputs
    NoValue, // Unsupported string, image, shader or material
    Unavailable, // Missing domain data
    Ambiguous, // Multiple storage domains for an unavailable native source
    Unstored, // Unsupported output storage type
    OutputLimit, // Output word limit exceeded
    GridLimit, // A voxel program reads more than OpMaxGrids grids
};
struct NodeFault {
    uint32_t Node;
    ops::Fault Fault;
};

// Evaluate unavailable native sources on their storage domain with the original value block offsets and a single output.
struct Split {
    Graph Graph;
    Domain Domain; // Unique source domain
    std::vector<uint32_t> Nodes; // Reader in the original graph by split node
    bool operator==(const Split &) const = default;
};
// Read split results through attributes converted to the evaluation domain.
struct Attribute {
    std::string Name;
    mx::Type Type;
    std::optional<Split> Source{};
    uint32_t Binding{~0u};
};
// Share ProgramFunction across graphs with the same shape.
struct Program {
    std::string Source;
    std::vector<Attribute> Attributes; // By attribute table slot, or by column list entry for a surface program
    uint32_t Needs; // Required point fields
    std::vector<mx::Type> Outputs; // Written as consecutive words
    uint32_t Sums{}; // A bit per output of a voxel program that adds up attributes times values that are the same at every voxel
};
std::expected<Program, std::vector<NodeFault>> Compile(const mx::Library &, const Graph &, Domain, const std::vector<Attribute> *surface_attributes = nullptr);

// Return none for matrices and types without Metal values.
std::optional<AttributeType> StorageOf(mx::Type);
} // namespace ops
