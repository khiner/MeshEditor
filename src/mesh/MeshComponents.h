#pragma once

#include "Range.h"

#include "mesh/MeshSchema.h"
#include "mesh/Subdivision.h"
#include "state/Entity.h"

struct RenderInstance {
    state::Entity Entity;
    uint32_t BufferIndex{0};
};
// Use entity slot plus one for GPU object IDs and reserve zero for the background.
constexpr uint32_t ObjectId(state::Entity e) { return state::Index(e) + 1; }

struct ModelsBuffer {
    Range InstanceRange{};
    uint32_t InstanceCount{0};
};

struct VertexStoreId {
    uint32_t StoreId;
};

// The owned mesh entity stores the instanced record.
struct MeshHandle {
    uint32_t StoreId{~0u};
};
// A terminal surface can publish controls. Keep the polygon resolution and rules sampled by that same cook.
struct DeferredSurface {
    uint32_t Levels{};
    SubdivisionRules Rules{};
    // A simultaneous polygon consumer keeps the evaluated record. In that case
    // the identity placement owns the display cage, just as it does in Edit mode.
    enum class Storage : uint8_t { None,
                                   Cage,
                                   Shared };
    Storage Input{};
    bool Shared() const { return Input == Storage::Shared; }
    explicit operator bool() const { return Input != Storage::None; }
    bool operator==(const DeferredSurface &) const = default;
};
// Display paths edit the drawn graph output in place.
struct EvaluatedMesh {
    uint32_t StoreId;
    // Identify the last node with output in the record or none for failed or unchained evaluations.
    std::vector<state::Entity> Tip{};
    DeferredSurface Deferred{};
};
// Retain authored normals in polygon corner order until base normals are available for offset encoding.
// Use existing custom offsets by halfedge for sources with explicit shading.
struct AuthoredCornerNormals {
    std::vector<vec3> Corners;
    std::vector<vec2> Offsets{};
};

struct ObjectExtrasTag {};
