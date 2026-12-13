#pragma once

#include "gpu/ConnectivityRef.h"
#include "gpu/Element.h"
#include "gpu/ElementWork.h"
#include "gpu/NamedAttributeRef.h"
#include "gpu/PlaneSide.h"

enum class FieldAdjacency : uint32_t {
    Domain, // Vertices across edges, edges at shared vertices, faces across their opposite halfedges
    EdgeLoop,
    EdgeRing,
    Radial, // All faces sharing an edge regardless of count or winding
};

// Read neighbors of live elements with one thread per slot.
struct NeighborFieldJob {
    DomainBlocks Blocks;
    ConnectivityRef Connectivity;
    uint32_t VertexSlot, FaceTriangleStartSlot, TriangleSlot;
    Element Domain;
    FieldAdjacency Adjacency;
    uint32_t Mean; // Use mean curvature when set and Gaussian curvature otherwise.
    uint32_t Complement;
    NamedAttributeRef Seed, Output;
    // Index labels and flags by element handle.
    // Flags record a root seed, a root distance with Parity, or growth state.
    SlotOffset Labels, Flags;
    SlotOffset Changed; // Set when a label or distance decreases
    SlotOffset Restrict; // Mask from List, or no slot to include all live elements
    SlotOffset List;
    uint32_t ListCount;
    uint32_t Parity; // After labeling, relax root distances from an initial unreached state.
};
// Compute fields from connectivity and positions with one thread per element slot.
// Plane Side requires a unit normal and scales tolerance by max(1, distance from the origin).
struct AttributeFieldJob {
    DomainBlocks Blocks;
    ConnectivityRef Connectivity;
    uint32_t VertexSlot;
    Element Domain;
    NamedAttributeRef Output;
    vec3 PlaneNormal;
    float PlaneOffset, Tolerance;
    PlaneSideKind Side;
};

// Use Any and All for booleans and Mean, Min and Max for numbers, componentwise for vectors.
// An integer mean rounds to the nearest integer, halves away from zero.
// Empty reductions return zero.
enum class DomainReduction : uint32_t {
    Any,
    All,
    Mean,
    Min,
    Max,
};
// Reduce source values with one thread per target element slot.
struct DomainConversionJob {
    DomainBlocks Blocks;
    ConnectivityRef Connectivity;
    NamedAttributeRef Source, Output;
    AttributeType Type;
    AttributeDomain From, To;
    DomainReduction Reduction;
};

// Copy boolean attributes to masks with one thread per word.
// Mask block b covers element block b at word Masks.Offset + 8b.
// Use zero masks for missing attributes.
struct AttributeMaskJob {
    NamedAttributeRef Attribute;
    uint32_t MembershipSlot; // The domain's block metadata
    SlotOffset Blocks, Masks; // The listed element blocks, one word each
    uint32_t Words;
};
