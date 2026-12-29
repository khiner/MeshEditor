#pragma once

#include "audio/AudioSchema.h"
#include "state/Entity.h"
#include <filesystem>
#include <vector>

// Tracks which RealImpact microphone entity is currently providing sample data for this mesh.
struct RealImpactActiveMicrophone {
    state::Entity Entity;
};
struct RealImpactMicrophone {
    uint32_t Index;
};
// Use impact order to map samples to mesh vertices on microphone changes.
struct RealImpactVertices {
    std::vector<uint32_t> Vertices; // InvalidOffset where the impact's vertex was deleted
    std::filesystem::path Samples; // Immutable sample file for every microphone.
};
