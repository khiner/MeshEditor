#pragma once

#include "Range.h"

#include "gpu/CustomNormal.h"
#include "mesh/MeshSchema.h"
#include "state/Entity.h"

#include <vector>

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
// Display paths edit the drawn graph output in place.
struct EvaluatedMesh {
    uint32_t StoreId;
    // Identify the last node with output in the record or none for failed or unchained evaluations.
    std::vector<state::Entity> Tip{};
};
// Retain authored normals in polygon corner order until base normals are available for offset encoding.
// Use existing custom offsets by halfedge for sources with explicit shading.
struct AuthoredCornerNormals {
    std::vector<vec3> Corners;
    std::vector<CustomNormal> Offsets{};
};

struct ObjectExtrasTag {};
