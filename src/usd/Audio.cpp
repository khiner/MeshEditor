#include "usd/Audio.h"
#include "usd/Scene.h"
#include <cstring>

namespace usd {
namespace {
template<Flat T> std::vector<T> ArrayOf(Prim prim, std::string_view name) {
    const auto array = GetArray<T>(prim, name);
    return array ? std::vector<T>{array->Elements.begin(), array->Elements.end()} : std::vector<T>{};
}
bool AllFinite(vec3 v) { return std::isfinite(v.x) && std::isfinite(v.y) && std::isfinite(v.z); }
} // namespace

void ReadAudio(const Stage &stage, const StageTime &timing, const Conversion &C, std::span<const SoundPrim> prims, Scene &scene) {
    const double kilograms = KilogramsPerUnit(stage);
    const auto problem = [&](std::string text) {
        if (!std::ranges::contains(scene.Problems, text)) scene.Problems.push_back(std::move(text));
    };
    const auto length = [&](float l) { return float(l * C.Scale); };
    for (const auto &[prim, node] : prims) {
        const auto names = PropertyNames(prim);
        const auto has = [&](std::string_view component) {
            const auto prefix = std::format("{}{}", MeshEditorNamespace, component);
            return std::ranges::any_of(names, [&](std::string_view name) { return name.starts_with(prefix); });
        };
        SceneSound sound{.Node = node};
        if (TypeName(prim) == "SpatialAudio") {
            auto &source = sound.Emitter.emplace();
            const auto time = [&](std::string_view key) {
                double code{};
                if (const auto attr = AttributeOf(prim, key)) {
                    const auto value = GetValue(*attr);
                    if (value && value->Type == UsdStorageTimeCode && value->Bytes.size() == sizeof(code))
                        std::memcpy(&code, value->Bytes.data(), sizeof(code));
                }
                return timing.Seconds(code);
            };
            const auto file = Get<AssetPath>(prim, "filePath").value_or(AssetPath{});
            source.Clip.File = file.Resolved.empty() ? file.Authored : file.Resolved;
            if (file.Resolved.empty()) problem(std::format("Missing audio asset {}", file.Authored));
            const auto mode = Get<Token>(prim, "playbackMode").value_or(Token{"onceFromStart"}).Text;
            const auto p = std::ranges::find(PlaybackModes, mode);
            if (p == PlaybackModes.end()) problem(std::format("Unknown playback mode {}", mode));
            else source.Mode = SoundMode(p - PlaybackModes.begin());
            const auto aural = Get<Token>(prim, "auralMode").value_or(Token{"spatial"}).Text;
            source.Spatial = aural != "nonSpatial";
            if (source.Spatial && aural != "spatial") problem(std::format("Unknown aural mode {}", aural));
            source.Start = time("startTime");
            source.End = time("endTime");
            source.Offset = Get<double>(prim, "mediaOffset").value_or(0.);
            source.Gain = Get<double>(prim, "gain").value_or(1.);
        }
        if (has("acousticMaterial:")) {
            static constexpr auto Defaults = materials::acoustic::All.front().Properties;
            bool valid = true;
            const auto value = [&](std::string_view name, double fallback, double unit, auto &&ok) {
                const auto v = Get<double>(prim, std::format("mesheditor:acousticMaterial:{}", name)).value_or(fallback / unit) * unit;
                if (std::isfinite(v) && ok(v)) return v;
                valid = false;
                return fallback;
            };
            const auto positive = [](double v) { return v > 0; };
            const auto non_negative = [](double v) { return v >= 0; };
            // Density is in kilograms per cubic meter, and Young's modulus in pascals.
            const double density_unit = kilograms / (C.Scale * C.Scale * C.Scale), modulus_unit = kilograms / C.Scale;
            sound.Material = AcousticMaterial{
                .Name = Get<std::string>(prim, "mesheditor:acousticMaterial:name").value_or(""),
                .Properties = {
                    .Density = value("density", Defaults.Density, density_unit, positive),
                    .YoungModulus = value("youngModulus", Defaults.YoungModulus, modulus_unit, positive),
                    .PoissonRatio = value("poissonRatio", Defaults.PoissonRatio, 1, [](double v) { return v > -1 && v < 0.5; }),
                    .Alpha = value("alpha", Defaults.Alpha, 1, non_negative),
                    .Beta = value("beta", Defaults.Beta, 1, non_negative),
                },
            };
            if (!valid) problem("Acoustic material values out of range take the default material's");
        }
        if (has("contactSurface:")) {
            static constexpr ContactSurface Defaults{};
            const auto value = [&](std::string_view name, float fallback) { return Get<float>(prim, std::format("mesheditor:contactSurface:{}", name)).value_or(fallback); };
            const auto scaled = [&](std::string_view name, float fallback) { return length(value(name, fallback / float(C.Scale))); };
            ContactSurface surface{
                .Name = Get<std::string>(prim, "mesheditor:contactSurface:name").value_or(""),
                .Roughness = scaled("roughness", Defaults.Roughness),
                .CorrelationLength = scaled("correlationLength", Defaults.CorrelationLength),
                .SpectralSlope = value("spectralSlope", Defaults.SpectralSlope),
                .ShortWavelength = scaled("shortWavelength", Defaults.ShortWavelength),
                .Waviness = scaled("waviness", Defaults.Waviness),
                .WavinessLength = scaled("wavinessLength", Defaults.WavinessLength),
                .Profile = ArrayOf<float>(prim, "mesheditor:contactSurface:profile"),
                .SampleSpacing = scaled("sampleSpacing", 0),
            };
            for (auto &height : surface.Profile) height = length(height);
            if (const auto file = Get<AssetPath>(prim, "mesheditor:contactSurface:normalTexture")) {
                if (file->Resolved.empty()) {
                    problem(std::format("The contact surface normal texture {} does not resolve, so it is left out", file->Authored));
                } else {
                    sound.SurfaceNormalFile = file->Resolved;
                    surface.NormalTexture = SurfaceNormalTexture{
                        .Uv = Get<std::string>(prim, "mesheditor:contactSurface:normalTexture:varname").value_or(UvSetName(0)),
                        .Scale = value("normalTexture:scale", 1),
                    };
                }
            }
            sound.Surface = std::move(surface);
            sound.SurfaceNormalImage = HeldImageOf(prim, "contactSurface:normalTexture:");
        }
        if (has("modalModes:")) {
            const auto name = [](std::string_view field) { return std::format("mesheditor:modalModes:{}", field); };
            ModalModes modes{{.Freqs = ArrayOf<float>(prim, name("frequencies")), .T60s = ArrayOf<float>(prim, name("t60s"))}};
            for (const auto &p : ArrayOf<Float3>(prim, name("positions"))) modes.Positions.push_back(C.Point(p));
            const auto shapes = ArrayOf<Float3>(prim, name("shapes"));
            const size_t n_modes = modes.Freqs.size(), n_points = modes.Positions.size();
            const bool valid = n_modes > 0 && n_points > 0 && modes.T60s.size() == n_modes && shapes.size() == n_modes * n_points &&
                std::ranges::all_of(modes.Freqs, [](float f) { return std::isfinite(f) && f > 0; }) && std::ranges::all_of(modes.T60s, [](float t) { return std::isfinite(t) && t >= 0; }) &&
                std::ranges::all_of(modes.Positions, [](vec3 p) { return AllFinite(p); }) && std::ranges::all_of(shapes, [](const Float3 &s) { return AllFinite(vec3{s[0], s[1], s[2]}); });
            if (!valid) {
                problem("Modal modes whose arrays do not match are left out");
            } else {
                // Point-major index i M + m for sample i and mode m.
                modes.Shapes.assign(n_points, std::vector<vec3>(n_modes));
                for (size_t i = 0; i < n_points; ++i) {
                    for (size_t m = 0; m < n_modes; ++m) modes.Shapes[i][m] = C.Direction(shapes[i * n_modes + m]);
                }
                modes.Vertices = ArrayOf<uint32_t>(prim, name("vertices"));
                modes.Indices = ArrayOf<uint32_t>(prim, name("indices"));
                if (modes.Indices.size() % 3u != 0 || !std::ranges::all_of(modes.Indices, [&](uint32_t i) { return i < n_points; })) {
                    problem("Modal sample surfaces with indices outside their sample points are left out");
                    modes.Indices.clear();
                }
                modes.OriginalFundamentalFreq = Get<float>(prim, name("originalFundamentalFrequency")).value_or(modes.Freqs.front());
                modes.BakedScale = C.ScaleFactors(Get<Float3>(prim, name("bakedScale")).value_or(Float3{1, 1, 1}));
                sound.Modes = std::move(modes);
            }
        }
        if (has("massProperties:")) {
            const auto inertia = Get<Float3>(prim, "mesheditor:massProperties:inertiaDiagonal").value_or(Float3{0, 0, 0});
            const auto axes = Get<Quatf>(prim, "mesheditor:massProperties:inertiaOrientation").value_or(Quatf{{0, 0, 0}, 1});
            sound.Mass = fastfem::MassProperties{
                .Mass = Get<double>(prim, "mesheditor:massProperties:mass").value_or(0) * kilograms,
                .CenterOfMass = C.Point(Get<Float3>(prim, "mesheditor:massProperties:centerOfMass").value_or(Float3{0, 0, 0})),
                .InertiaDiagonal = vec3{inertia[0], inertia[1], inertia[2]} * float(kilograms * C.Scale * C.Scale),
                .InertiaOrientation = C.FrameRotation(quat{axes.Real, axes.Imaginary[0], axes.Imaginary[1], axes.Imaginary[2]}),
            };
        }
        sound.Gain = Get<float>(prim, "mesheditor:modalGain");
        if (has("modalTuning:")) {
            sound.Tuning = ModalTuning{
                .FundamentalFreq = Get<float>(prim, "mesheditor:modalTuning:fundamentalFrequency"),
                .T60Scale = Get<float>(prim, "mesheditor:modalTuning:t60Scale").value_or(1.f),
            };
        }
        if (const auto model = Get<Token>(prim, "mesheditor:soundVerticesModel")) {
            if (model->Text == "samples") sound.Model = SoundVerticesModel::Samples;
            else if (model->Text == "modal") sound.Model = SoundVerticesModel::Modal;
            else problem(std::format("The sound vertices model {} is left out", model->Text));
        }
        const auto vertices = ArrayOf<uint32_t>(prim, "mesheditor:vertexSamples:vertices");
        const auto files_attribute = AttributeOf(prim, "mesheditor:vertexSamples:files");
        const auto files = files_attribute ? GetArray<AssetPath>(*files_attribute).value_or(std::vector<AssetPath>{}) : std::vector<AssetPath>{};
        const auto first = ArrayOf<uint64_t>(prim, "mesheditor:vertexSamples:first");
        const auto end = ArrayOf<uint64_t>(prim, "mesheditor:vertexSamples:end");
        const auto levels = ArrayOf<float>(prim, "mesheditor:vertexSamples:level");
        const auto mismatch = [&](const auto &v) { return !v.empty() && v.size() != vertices.size(); };
        if (vertices.size() != files.size() || mismatch(first) || mismatch(end) || mismatch(levels)) {
            problem("Vertex samples whose vertices and files do not match are left out");
        } else {
            for (size_t i = 0; i < vertices.size(); ++i) {
                if (files[i].Resolved.empty()) problem(std::format("The sound file {} does not resolve, so it is left out", files[i].Authored));
                else {
                    const ClipRange range{first.empty() ? 0 : first[i], end.empty() || end[i] == UINT64_MAX ? std::nullopt : std::optional{end[i]}};
                    const float level = levels.empty() ? 1.f : levels[i];
                    if ((range.End && *range.End < range.First) || !std::isfinite(level) || level < 0) problem("Invalid sample range or level");
                    else sound.Samples.push_back({vertices[i], files[i].Resolved, range, level});
                }
            }
        }
        scene.Sounds.push_back(std::move(sound));
    }
}
} // namespace usd
