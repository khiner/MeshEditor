#pragma once

#include "metal/Extent2D.h"
#include "numeric/mat4.h"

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
#define MODEL_FUNCTION(...)                                                                                                       \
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
// Grids listed in MeshEditorML's common/standalone/depth_anything_3.py
inline constexpr Extent2D DepthExtents[]{{504, 504}, {504, 448}, {448, 504}, {504, 406}, {406, 504}, {504, 378}, {378, 504}, {504, 336}, {336, 504}, {504, 308}, {308, 504}, {504, 280}, {280, 504}, {504, 252}, {252, 504}, {504, 210}, {210, 504}};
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
// `texels` has four linear floats per texel, of an image of width over height `aspect`. Points and metric depth are fitted to `fov`, its vertical field of view in radians, if it isn't zero.
MODEL_FUNCTION(bool EstimateImage(std::string_view node, std::span<const float> texels, Extent2D grid, float fov, float aspect, std::span<float> estimate));

struct FacedMesh {
    std::vector<float> Positions; // Three per vertex
    std::vector<uint32_t> Sizes, Corners; // Corner count per face, and the faces' vertex indices, concatenated
    std::vector<float> Uvs; // Two per corner, read only by WritePaintedMesh
};
// Write a binary PLY, which also has a color per face. Fails where the extraction program finds its quads off the mesh. A face that repeats a directed edge of an earlier face is omitted.
MODEL_FUNCTION(bool WriteMeshQuads(const FacedMesh &mesh, uint32_t seed, const std::filesystem::path &file));

inline constexpr uint32_t MaskImageSide{1008}, MaskSide{288};
// MaskSide by MaskSide floats from 0 to 1: the maximum over the detections that score above 0.5. The image is MaskImageSide texels a side.
MODEL_FUNCTION(bool ImageMask(std::string_view prompt, std::span<const std::byte> image, std::span<float> mask));

// The two groups of each join, in join order: each face is a group, and each join creates the next. The mesh has +Y up.
MODEL_FUNCTION(std::optional<std::vector<uint32_t>> MeshParts(const FacedMesh &mesh));
// Parts are numbered in the order of their first faces. `count` is clamped to the face count.
std::vector<uint32_t> PartLabels(std::span<const uint32_t> joins, uint32_t count);

// Write a binary glTF file with a skeleton and per-vertex joint weights.
// `parents` and `joints` are empty or a skeleton to keep, as in Rig with each joint after its parent. The file then names each joint by its index, in whatever order the library writes the joints.
MODEL_FUNCTION(bool RigMesh(const FacedMesh &mesh, std::span<const int32_t> parents, std::span<const float> joints, const std::filesystem::path &rigged));
struct Rig {
    std::vector<std::string> Names;
    std::vector<int32_t> Parents; // -1 for a root
    std::vector<float> Joints; // Rest positions, in the mesh's space
    // Per vertex: position, four joints, and their weights, which sum to one
    std::vector<float> Points;
    std::vector<uint16_t> Bones;
    std::vector<float> Weights;
    std::optional<uint32_t> ParentOf(uint32_t joint) const { return Parents[joint] >= 0 ? std::optional{uint32_t(Parents[joint])} : std::nullopt; }
};
// Keys of bone deltas from rest, MotionRate a second from zero
struct Motion {
    std::vector<uint32_t> Bones; // Of the armature. The first also moves.
    std::vector<float> Rotations; // Per bone of Bones, then per key: x, y, z, w
    std::vector<float> Positions; // Per key: three floats
};
inline constexpr float MotionRate{30.f}; // Keys per second
inline constexpr float MinTextMotionSeconds{2.f}, MaxTextMotionSeconds{10.f}, MinVideoMotionSeconds{.1f}, MaxVideoMotionSeconds{60.f};
// `parents` has -1 for a root and each bone after its parent. `rest` has each bone's rest matrix in the armature's space, without its own scale.
// File layout: the counts of bones and keys, then a Motion's Bones, Rotations and Positions.
MODEL_FUNCTION(bool WriteMotion(std::string_view prompt, float seconds, uint64_t seed, std::span<const int32_t> parents, std::span<const numeric::mat4> rest, const std::filesystem::path &file));
struct VideoMotion {
    float Start{0.f}, Seconds{10.f};
    float FieldOfView{.9272952f}; // Of the picture's diagonal. The focal length is then the diagonal, as the model's authors assume for an unknown camera.
    bool LevelGround{true};
};
// The motion of the person who takes up the most of the video. The side of the armature that faces +Z faces the video's camera when the person does.
MODEL_FUNCTION(bool WriteVideoMotion(const std::filesystem::path &video, const VideoMotion &, std::span<const int32_t> parents, std::span<const numeric::mat4> rest, const std::filesystem::path &file));
std::optional<Motion> ReadMotion(const std::filesystem::path &file);

// Encoded image files. MetallicRoughness has metallic in blue and roughness in green.
struct MaterialImages {
    std::vector<std::byte> BaseColor, MetallicRoughness;
};

// Write a binary glTF file of a material and its two PNG images, 2,048 texels a side.
// The mesh has +Y up, and the side the image shows faces +Z. The object is cut out by transparency, or else by the system's subject mask.
MODEL_FUNCTION(bool WritePaintedMesh(const FacedMesh &mesh, std::span<const std::byte> rgba, Extent2D extent, uint64_t seed, const std::filesystem::path &file));

// The lowest index on ties. Three floats per point, and `points` must not be empty.
std::vector<uint32_t> NearestPoints(std::span<const float> points, std::span<const float> queries);

// Seed zero selects the most likely answer, and any other seed samples one.
MODEL_FUNCTION(std::optional<std::string> Answer(std::string_view node, std::string_view prompt, int32_t seed, std::span<const std::byte> rgba = {}, Extent2D extent = {}));
void ReleaseIdleModels();
// The tokens of `NODE.prompt` with `key` replaced by `value`, then `{prompt}` by the prompt. With `special`, a special token named in the text becomes that token, and plain text otherwise.
std::vector<int32_t> Tokens(std::string_view node, std::string_view prompt, std::string_view key = {}, std::string_view value = {}, bool special = true);
// With the first and last tokens, at most `length` in all. The vocabulary is `NODE.vocab`.
std::vector<int32_t> ClipTokens(std::string_view node, std::string_view prompt, size_t length);

inline constexpr uint32_t TextImageSide{1024};
// Up to four pictures, which the prompt changes or names as `image 1` and so on, or a depth map with near white for the image to follow.
// All are TextImageSide texels a side, the map with one byte per texel, and the image is opaque.
// A map and its image may instead have an `extent` of DepthImageSide for one side and TextImageSide for the other.
MODEL_FUNCTION(std::vector<std::byte> TextImage(std::string_view node, std::string_view prompt, int32_t seed, std::span<const std::vector<std::byte>> pictures, std::span<const std::byte> depth = {}, Extent2D extent = {TextImageSide, TextImageSide}));
// The shortest side of an image from a depth map that holds `texels`, which are at most TextImageSide
constexpr uint32_t DepthImageSide(uint32_t texels) { return std::max((texels + 63u) / 64u * 64u, 256u); }

// Linear floats, row by row from the top
struct ModelImage {
    Extent2D Extent;
    uint32_t Components;
    std::vector<float> Texels;
};
// File layout: per image, its width, height and components, then its texels as 16-bit floats.
bool WriteImages(const std::filesystem::path &file, std::span<const ModelImage>);
std::vector<ModelImage> ReadImages(const std::filesystem::path &file);
// Base color, normal, height, roughness and metallic, 512 texels a side. The normal has y up, mapped from [-1, 1] to [0, 1].
// The prompt is the text, or the center square of a picture where given.
MODEL_FUNCTION(std::vector<ModelImage> MaterialMaps(std::string_view node, std::string_view prompt, std::span<const std::byte> picture, Extent2D extent, int32_t seed, bool tileable));

// The system's mask of a photo's subject: a float per texel, all zero without a subject
MODEL_FUNCTION(bool SubjectMask(std::span<const std::byte> rgba, Extent2D extent, std::span<float> mask));
// The system's boxes around each person in a picture, from head to feet: left, top, right and bottom, in texels from the picture's left and top
MODEL_FUNCTION(std::vector<numeric::vec4> PeopleBoxes(std::span<const std::byte> rgba, Extent2D extent));

inline constexpr uint32_t HearingRate{16000};
// One channel at HearingRate. Empty for a clip without speech.
MODEL_FUNCTION(std::optional<std::string> HeardText(std::span<const float> samples));

enum class FaceIdentity : uint8_t { Claire,
                                    James,
                                    Mark };
enum class FaceEmotion : uint8_t { Neutral,
                                   Amazement,
                                   Anger,
                                   Cheekiness,
                                   Disgust,
                                   Fear,
                                   Grief,
                                   Joy,
                                   OutOfBreath,
                                   Pain,
                                   Sadness };
struct FaceStyle {
    FaceIdentity Identity{};
    FaceEmotion Emotion{};
    float EmotionStrength{1.f};
    float Strength{1.f};
};
// ARKit's names, then NVIDIA's tongue shapes. The model never moves the eyes' directions, jawLeft, jawRight, mouthLeft, mouthRight and tongueOut.
inline constexpr std::array<std::string_view, 55> FaceShapes{
    "eyeBlinkLeft",
    "eyeSquintLeft",
    "eyeWideLeft",
    "eyeBlinkRight",
    "eyeSquintRight",
    "eyeWideRight",
    "jawForward",
    "jawOpen",
    "mouthClose",
    "mouthFunnel",
    "mouthPucker",
    "mouthSmileLeft",
    "mouthSmileRight",
    "mouthFrownLeft",
    "mouthFrownRight",
    "mouthDimpleLeft",
    "mouthDimpleRight",
    "mouthStretchLeft",
    "mouthStretchRight",
    "mouthRollLower",
    "mouthRollUpper",
    "mouthShrugLower",
    "mouthShrugUpper",
    "mouthPressLeft",
    "mouthPressRight",
    "mouthLowerDownLeft",
    "mouthLowerDownRight",
    "mouthUpperUpLeft",
    "mouthUpperUpRight",
    "browDownLeft",
    "browDownRight",
    "browInnerUp",
    "browOuterUpLeft",
    "browOuterUpRight",
    "cheekPuff",
    "cheekSquintLeft",
    "cheekSquintRight",
    "noseSneerLeft",
    "noseSneerRight",
    "tongueTipUp",
    "tongueTipDown",
    "tongueTipLeft",
    "tongueTipRight",
    "tongueRollUp",
    "tongueRollDown",
    "tongueRollLeft",
    "tongueRollRight",
    "tongueUp",
    "tongueDown",
    "tongueLeft",
    "tongueRight",
    "tongueIn",
    "tongueStretch",
    "tongueWide",
    "tongueNarrow",
};
inline constexpr float FaceRate{60.f}; // Keys per second
// `samples` is one channel at HearingRate. File layout: the weights of FaceShapes for each key.
MODEL_FUNCTION(bool WriteFace(std::span<const float> samples, const FaceStyle &style, const std::filesystem::path &file));
std::vector<float> ReadFace(const std::filesystem::path &file);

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
inline constexpr std::array<std::string_view, 7> SpeechLanguages{"en", "de", "es", "fr", "it", "pl", "pt"};
// The part of a voice's recording that CloneSpeech takes: all of it, or 5 to 10 seconds between two pauses of one over 10 seconds. One channel at SpeechRate
MODEL_FUNCTION(std::span<const float> VoicePart(std::span<const float> samples));
// Speak in the voice of a recording whose words `words` returns, as Speak does. `language` is one of SpeechLanguages.
MODEL_FUNCTION(bool CloneSpeech(std::string_view text, std::string_view language, std::span<const float> voice, const std::function<std::string()> &words, uint32_t seed, const std::function<void(std::span<const float>)> &spoken));

// Positions and linear Colors hold three floats per vertex, Metallic and Roughness one. Triangles wind counterclockwise seen from outside.
struct ColoredMesh {
    std::vector<float> Positions, Colors;
    std::vector<uint32_t> Indices;
    std::vector<float> Metallic{}, Roughness{};
};
inline constexpr uint32_t ObjectGrid{512};
// The mesh is in a cube of side 1 centered at the origin with +Y up. The object is cut out as in WritePaintedMesh.
MODEL_FUNCTION(std::optional<ColoredMesh> ObjectMesh(std::span<const std::byte> rgba, Extent2D extent, uint64_t seed));
inline constexpr uint32_t SurfaceValues{6}; // sRGB-encoded color, metallic, roughness and opacity
// A voxel is three coordinates: z, y, x.
// Each voxel's 27 neighbors as rows, in the order of a 3 by 3 by 3 kernel with z outermost. The entry for a missing neighbor is the voxel count.
std::vector<int32_t> VoxelNeighbors(std::span<const int32_t> coords);
// Each voxel has eight logits, and the children with positive ones are kept. Append each one's row among all the voxels' eight children, and its coordinates on the grid of twice the side.
void KeptChildren(std::span<const int32_t> coords, std::span<const float> logits, std::vector<int32_t> &rows, std::vector<int32_t> &children);
// `features` holds seven floats per voxel: three position its vertex, three flag which of its edges the surface crosses, and the last weights how a crossed edge's quad splits into triangles.
// `colors` holds SurfaceValues floats per voxel. Each sheet is oriented outward and has its own vertices (see Voxels.cpp).
ColoredMesh DualGridMesh(std::span<const float> features, std::span<const int32_t> coords, std::span<const float> colors);
// Six features per voxel: the position of its vertex within it, three floats from 0 to 1, and whether the surface crosses each of its three edges at its far corner, 0 or 1.
// The mesh is in a cube of side 1 centered at the origin with +Y up. Adjacent triangles share their vertices: an edge of only one triangle is an open edge.
void MeshVoxels(std::span<const float> positions, std::span<const uint32_t> triangles, std::vector<int32_t> &coords, std::vector<float> &features);
// The containing voxels of the grid of half the side, in coordinate order, and each voxel's row among their eight children, as in KeptChildren
void VoxelParents(std::span<const int32_t> coords, std::vector<int32_t> &above, std::vector<int32_t> &rows);
// `table` holds `width` neighbors per row, and an entry equal to the row count means no row. `rows` and the result are in increasing order.
std::vector<int32_t> RowsWithin(std::span<const int32_t> rows, std::span<const int32_t> table, uint32_t width, uint32_t rings);
// Each entry becomes its index in `among`, or the size of `among` if it is not in it. The table's entries range from 0 to `count`, which means none.
std::vector<int32_t> TableAmong(std::span<const int32_t> rows, std::span<const int32_t> among, std::span<const int32_t> table, uint32_t width, size_t count);
// SurfaceValues floats per position: the trilinear blend of the eight voxels whose centers surround it, normalized over those that exist, or zeros if none does
std::vector<float> VoxelValues(std::span<const float> values, std::span<const int32_t> coords, std::span<const float> positions);
// Print the failure, and return false.
bool Failed(const char *what, const char *error);
// Write the runs one after another.
bool WriteRuns(const std::filesystem::path &file, std::span<const std::span<const std::byte>> runs);
// A binary glTF file with one buffer view per run. `members` is the rest of its JSON, without the outer braces.
bool WriteGlb(const std::filesystem::path &file, std::string_view members, std::span<const std::span<const std::byte>> runs);

// `color`, and `albedo` and `normal` where given, hold four linear floats per texel, of which the denoiser reads the first three. The result keeps the color's fourth.
MODEL_FUNCTION(bool DenoiseImage(std::span<const float> color, Extent2D extent, std::span<const float> albedo, std::span<const float> normal, std::span<float> denoised));

inline constexpr uint32_t StemRate{44'100}, StemCount{4};
// Stereo frames, each of which becomes the drums, bass, other and vocals in stereo
MODEL_FUNCTION(std::vector<float> SeparateAudio(std::span<const float> stereo));

inline constexpr uint32_t VoiceRate{44'100};
// Speak `speech` in the voice of `voice`, with its timing and level. Both are one channel at HearingRate, and the result one at VoiceRate. Empty if `voice` is silent.
MODEL_FUNCTION(std::vector<float> ConvertVoice(std::span<const float> speech, std::span<const float> voice));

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

// A stream computed a hop at a time, off the audio thread (see audio/WorkerStream.h)
struct HopStream {
    struct Shape {
        uint32_t Rate, Hop; // Frames per second and per Run
        uint32_t Inputs, Outputs; // Channels, at most two. A source has no inputs.
        uint32_t Ahead; // Frames that last as long as the slowest Run may take
    };
    explicit HopStream(Shape format) : Format{format} {}
    virtual ~HopStream() = default;
    // Interleaved frames. Return false to end the stream. Always called on the same thread.
    virtual bool Run(std::span<const float> in, std::span<float> out) = 0;
    // Whether a source runs again with this many frames waiting, at most a second. Called on Run's thread, before each Run and after each read.
    virtual bool Continues(uint32_t waiting) { return waiting <= Format.Ahead; }

    const Shape Format;
};
struct MusicSteering {
    std::string Prompt;
    std::string ClipName; // Identifies the clip's content, empty for none
    std::function<std::vector<float>()> Clip; // One channel at HearingRate
    float ClipShare{};
    bool Drums{true};
    float PromptGuidance{}, DrumGuidance{};
    float Temperature{};
    uint32_t TopK{};
    uint32_t Seed{}; // A new seed starts the music again.
};
struct MusicStream : HopStream {
    using HopStream::HopStream;
    virtual void Set(MusicSteering) = 0;
};
MODEL_FUNCTION(std::shared_ptr<MusicStream> MakeMusicStream());
// Indexed by graph::Timbre: the networks of MeshEditorML's models/rave
struct Timbre {
    std::string_view Name;
    uint32_t Rate, Block;
};
inline constexpr Timbre Timbres[]{
    {"guitar_iil", 48'000, 2048},
    {"sax_soprano_franziskaschroeder", 48'000, 2048},
    {"organ_archive", 48'000, 2048},
    {"organ_archive_b512", 48'000, 512},
    {"organ_bach", 48'000, 2048},
    {"mrp_strengjavera", 44'100, 2048},
    {"voice_vocalset", 48'000, 2048},
    {"voice_hifitts", 48'000, 2048},
    {"voice_jvs", 44'100, 2048},
    {"voice_vctk", 44'100, 2048},
    {"voice-multi", 48'000, 2048},
    {"birds_motherbird", 48'000, 2048},
    {"birds_pluma", 48'000, 2048},
    {"birds_dawnchorus", 48'000, 512},
    {"water_pondbrain", 48'000, 2048},
    {"humpbacks_pondbrain", 48'000, 2048},
    {"marinemammals_pondbrain", 48'000, 2048},
    {"magnets", 48'000, 2048},
    {"crozzoli_bigensemblesmusic", 48'000, 2048},
};
struct TimbreSettings {
    float Mix{1.f};
    float Variation{1.f}; // Scale of the random part of the network's latent values
};
struct TimbreStream : HopStream {
    using HopStream::HopStream;
    virtual void Set(TimbreSettings) = 0;
};
MODEL_FUNCTION(std::shared_ptr<TimbreStream> MakeTimbreStream(const Timbre &timbre));
} // namespace ml
