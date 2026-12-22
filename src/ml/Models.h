#pragma once

#include "metal/Extent2D.h"

#include <dlfcn.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <functional>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <vector>

// Model functions block, so call the slow ones off the main thread.
// Each returns false, empty, none or null if its model is not installed or it fails.
// A byte image is four sRGB-encoded bytes per texel, row by row from the top.
namespace ml {
// Set by MESHEDITOR_ML. Without it no model is found installed, and each MODEL_FUNCTION returns an empty result.
#ifdef ML_MODELS
inline constexpr bool ModelNodesBuilt{true};
#define MODEL_FUNCTION(...) __VA_ARGS__
#else
inline constexpr bool ModelNodesBuilt{false};
#define MODEL_FUNCTION(...) \
    _Pragma("clang diagnostic push") _Pragma("clang diagnostic ignored \"-Wunused-parameter\"") inline __VA_ARGS__ { return {}; } \
    _Pragma("clang diagnostic pop")
#endif
// MESHML_NODES and MESHML_RESULTS, or ~/.meshml/nodes and ~/.meshml/results if unset
std::filesystem::path ModelsFolder(), ResultsFolder();
std::filesystem::path FileOf(std::string_view node, std::string_view extension);
bool Installed(std::string_view node);
// A model is unloaded after this long without a run, since its weights take up to 14 GB.
inline constexpr std::chrono::minutes IdleTime{10};
// `Library` starts with a function pointer per name. The file is never closed.
template<typename Library, size_t N> std::optional<Library> LoadLibrary(const std::filesystem::path &file, const char *const (&names)[N]) {
    void *handle = dlopen(file.c_str(), RTLD_NOW | RTLD_LOCAL);
    std::array<void *, N> found{};
    for (size_t i = 0u; handle && i < N; ++i) found[i] = dlsym(handle, names[i]);
    if (std::ranges::contains(found, nullptr)) return {};
    Library library{};
    std::memcpy(&library, found.data(), sizeof found);
    return library;
}

using mtl::Extent2D;
// Nearest by aspect ratio
inline Extent2D NearestExtent(std::span<const Extent2D> extents, Extent2D image) {
    const auto aspect = float(image.Width) / float(image.Height);
    return *std::ranges::min_element(extents, {}, [&](Extent2D e) { return std::abs(std::log(float(e.Width) / float(e.Height) / aspect)); });
}
// Grids listed in MeshEditorML's models/depth-anything-3/export.py
inline constexpr Extent2D DepthExtents[]{{504, 504}, {504, 280}, {280, 504}, {504, 378}, {378, 504}};
// Grids listed in MeshEditorML's models/moge-3/export.py
inline constexpr Extent2D NormalExtents[]{{672, 672}, {768, 576}, {576, 768}, {896, 512}, {512, 896}};
struct Estimator {
    std::string_view Node, Model;
    std::span<const Extent2D> Extents;
    uint32_t Components; // Floats per texel of the output
};
inline constexpr Estimator Estimators[]{
    // Depth as a fraction of the farthest depth, and confidence from 0 to 1
    {"image2depth", "image2depth", DepthExtents, 2u},
    // The normal (x right, y up, z toward the viewer) mapped from [-1, 1] to [0, 1], then the mask of the texels that show a surface
    {"image2normal", "image2normal", NormalExtents, 4u},
    // The point in metres from the camera (x right, y up, z toward the viewer, so z is negative in front of it), then the surface mask
    {"image2points", "image2normal", NormalExtents, 4u},
    // Metres in front of the camera, or zero for no surface
    {"image2metricdepth", "image2normal", NormalExtents, 1u},
};
// Four linear floats per texel
MODEL_FUNCTION(bool EstimateImage(std::string_view node, std::span<const float> texels, Extent2D grid, std::span<float> estimate));

inline constexpr uint32_t MaskImageSide{1008}, MaskSide{288};
// MaskSide by MaskSide floats from 0 to 1: the maximum over the detections that score above 0.5. The image is MaskImageSide texels a side.
MODEL_FUNCTION(bool ImageMask(std::string_view prompt, std::span<const std::byte> image, std::span<float> mask));

// Seed zero selects the most likely answer, and any other seed samples one.
MODEL_FUNCTION(std::optional<std::string> Answer(std::string_view node, std::string_view prompt, int32_t seed, std::span<const std::byte> rgba = {}, Extent2D extent = {}));
void ReleaseIdleModels();
// The tokens of `NODE.prompt` with `key` replaced by `value`, then `{prompt}` by the prompt. With `special`, a special token named in the text becomes that token, and plain text otherwise.
std::vector<int32_t> Tokens(std::string_view node, std::string_view prompt, std::string_view key = {}, std::string_view value = {}, bool special = true);

inline constexpr uint32_t TextImageSide{1024};
// With a picture, edit it as the prompt describes. Both are TextImageSide texels a side, and the image is opaque.
MODEL_FUNCTION(std::vector<std::byte> TextImage(std::string_view node, std::string_view prompt, int32_t seed, std::span<const std::byte> picture));

// The system's mask of a photo's subject: a float per texel, all zero without a subject
MODEL_FUNCTION(bool SubjectMask(std::span<const std::byte> rgba, Extent2D extent, std::span<float> mask));

inline constexpr uint32_t HearingRate{16000};
// One channel at HearingRate
MODEL_FUNCTION(std::optional<std::string> HeardText(std::span<const float> samples));

inline uint32_t NearestLength(std::span<const uint32_t> lengths, float seconds) {
    return *std::ranges::min_element(lengths, {}, [&](uint32_t length) { return std::abs(float(length) - seconds); });
}
inline constexpr uint32_t SoundRate{44100}, MusicRate{48000};
inline constexpr std::array<uint32_t, 5> SoundSeconds{1, 2, 5, 10, 20};
inline constexpr std::array<uint32_t, 4> MusicSeconds{10, 20, 30, 60};
// `seconds` is one of the listed lengths. Interleaved stereo frames
MODEL_FUNCTION(std::vector<float> TextSound(std::string_view description, uint32_t seconds, int32_t seed));
MODEL_FUNCTION(std::vector<float> TextMusic(std::string_view description, uint32_t seconds, int32_t seed));

inline constexpr uint32_t SpeechRate{24000};
// Call `spoken` with each sentence or two, one channel at SpeechRate, as the model finishes it. A voice whose name starts with b is British, and any other American.
MODEL_FUNCTION(bool Speak(std::string_view text, std::string_view voice, const std::function<void(std::span<const float>)> &spoken));

// `color`, and `albedo` and `normal` where given, hold four linear floats per texel, of which the denoiser reads the first three. The result keeps the color's fourth.
MODEL_FUNCTION(bool DenoiseImage(std::span<const float> color, Extent2D extent, std::span<const float> albedo, std::span<const float> normal, std::span<float> denoised));

inline constexpr uint32_t StemRate{44'100}, StemCount{4};
// Stereo frames, each of which becomes the drums, bass, other and vocals in stereo
MODEL_FUNCTION(std::vector<float> SeparateAudio(std::span<const float> stereo));

inline constexpr uint32_t PedalBlock{128}; // Frames per call
// An effect on one mono stream
struct EffectStream {
    virtual ~EffectStream() = default;
    // The main thread calls it, also while the audio thread runs blocks.
    // `choice` is the pedal, or whether to use the larger of the unit's two voice networks. `mix` is the share of the isolated voice in the output, from 0 to 1.
    virtual void Set(uint32_t choice, float mix) = 0;
    virtual bool Run(std::span<const float, PedalBlock> in, std::span<float, PedalBlock> out) = 0;
};
MODEL_FUNCTION(std::shared_ptr<EffectStream> MakePedalStream());
// The system's sound isolation unit, whose output is delayed by its latency
std::shared_ptr<EffectStream> MakeVoiceStream(double rate);
} // namespace ml
