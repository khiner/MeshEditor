#pragma once

#include "AudioSamples.h"
#include "numeric/quat.h"
#include "numeric/vec3.h"

#include <expected>

using numeric::quat, numeric::vec3;

// RealImpact orders listener positions by MicId, DistanceMm and AngleDeg (https://github.com/samuel-clarke/RealImpact).
// Load recordings separately for each impact.

namespace RealImpact {
namespace fs = std::filesystem;

static constexpr uint32_t NumListenerPoints = 600;
static constexpr uint32_t NumImpactVertices = 5;
static constexpr uint32_t NumMics = 15; // Number of microphones in the vertical microphone array
static constexpr float MicBarLengthMm = 1890 - 70;
// Measurements use a calibrated Dayton Audio EMM6 microphone.
// Reference: https://www.amazon.com/Dayton-Audio-EMM-6-Measurement-Microphone/dp/B002KI8X40.
static constexpr float MicLengthMm = 190.5, MicWidthMm = 22.352;
// Listener point closest to the front-center of the object's hemisphere of microphone positions.
static constexpr uint32_t CenteredListenerIndex = 263;
// Convert RealImpact Z-up to Y-up and rotate 180° to face forward.
extern const quat ObjectRotationToYUp;

struct ListenerPoint {
    long Index;
    long MicId; // [0, NumMics - 1], bottom -> top
    long DistanceMm;
    long AngleDeg;

    // Pass false for the listener at the mic head or true for the mic center half a length away.
    vec3 GetPosition(vec3 world_up = {0, 1, 0}, bool mic_center = false) const;
};

struct Source {
    std::string Name;
    fs::path Mesh, Samples; // Samples is empty for datasets imported without recordings.
    std::array<vec3, NumImpactVertices> Positions;
    std::vector<ListenerPoint> Listeners;
};

std::expected<Source, std::string> LoadSource(const state::Registry &, const fs::path &);

// Check the directory name and required files and return the object name or an error.
std::expected<std::string, std::string> ValidateDirectory(const fs::path &);

// Return 48 kHz frames per impact vertex keyed by realimpact://<file>/li<listener>_impact<impact>.
std::expected<std::array<LoadedSample, NumImpactVertices>, std::string> LoadSamples(const state::Registry &, const fs::path &file, long listener_point_index);
std::optional<std::pair<fs::path, long>> SampleGroupFromKey(const fs::path &key);
std::optional<std::string> FindObjectName(const fs::path &start_path);
std::optional<std::string_view> FindMaterialName(std::string_view);
std::vector<ListenerPoint> LoadListenerPoints(const fs::path &directory);
std::array<vec3, NumImpactVertices> LoadPositions(const fs::path &directory);
} // namespace RealImpact
