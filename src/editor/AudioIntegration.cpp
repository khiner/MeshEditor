#include "editor/AudioIntegration.h"
#include "Parallel.h"
#include "ProcessEvents.h"
#include "animation/AnimationData.h"
#include "graph/AudioGraphs.h"
#include "graph/Graph.h"
#include "project/Assets.h"
#include "project/Project.h"
#include "timeline/Timeline.h"
#include "viewport/ViewCameraOps.h"

#include "action/Audio.h"
#include "action/Errors.h"
#include "audio/AudioDevice.h"
#include "audio/AudioGraphRender.h"
#include "audio/AudioOutputConfig.h"
#include "audio/AudioQueries.h"
#include "audio/ContactScene.h"
#include "audio/FftAnalysis.h"
#include "audio/ModalSolve.h"
#include "audio/RealImpact.h"
#include "editor/AudioExcitation.h"
#include "editor/AudioJobs.h"
#include "editor/PosedVertex.h"
#include "graph/Graph.h"
#include "mesh/MeshChanges.h"
#include "physics/PhysicsContact.h"
#include "physics/PhysicsSystem.h"
#include "physics/PhysicsTypes.h"
#include "scene/Instance.h"
#include "scene/SceneChanges.h"
#include "viewport/FrameState.h"
#include "viewport/Viewport.h"

#include <print>
#include <unordered_set>

using state::On;

namespace fs = std::filesystem;

using std::ranges::iota_view, std::ranges::to;
using std::views::filter, std::views::transform;

namespace {
void EditSamples(state::Registry &r, state::Entity e, auto edit) {
    if (r.stores<VertexSamples>(e)) r.patch<VertexSamples>(e, edit);
    else {
        auto samples = r.all_of<VertexSamples>(e) ? r.get<const VertexSamples>(e) : VertexSamples{};
        edit(samples);
        r.store<VertexSamples>(e, std::move(samples));
    }
}

// One RealImpact microphone supplies all the vertices in a group, including those referenced by recorded hits.
bool LoadImpacts(state::Registry &r, const fs::path &path, long listener, state::Entity e = state::Null) {
    auto samples = RealImpact::LoadSamples(r, path, listener);
    if (!samples) {
        action::Fail(r, std::move(samples.error()));
        return false;
    }
    auto &files = r.Resources.get<AudioSamples>().Files;
    for (auto &[key, frames] : *samples) {
        auto media = std::make_shared<ClipMedia>(ClipMedia{48000, 1, std::move(frames)});
        media->Prepare();
        files[{key, {}}].Media = std::move(media);
    }
    if (e != state::Null) {
        const auto &vertices = r.get<const RealImpactVertices>(e).Vertices;
        EditSamples(r, e, [&](VertexSamples &value) {
            for (const auto &[vertex, sample] : std::views::zip(vertices, *samples)) {
                if (vertex == InvalidOffset) continue;
                auto &clip = value.Clips[vertex];
                clip = {sample.first, clip.Range, clip.Level};
            }
        });
    }
    return true;
}
} // namespace

void SetImpactMicrophone(state::Registry &r, state::Entity sound, state::Entity microphone) {
    const auto &path = r.get<const RealImpactVertices>(sound).Samples;
    if (path.empty() || LoadImpacts(r, path, r.get<const RealImpactMicrophone>(microphone).Index, sound))
        r.emplace_or_replace<RealImpactActiveMicrophone>(sound, microphone);
}

void StoreEmitter(state::Registry &r, state::Entity e, AudioEmitter value) {
    const auto schedule = [](const AudioEmitter &s) { return std::tie(s.Clip, s.Mode, s.Start, s.End, s.Offset, s.Spatial); };
    if (const auto *current = r.try_get<const AudioEmitter>(e); current && schedule(value) != schedule(*current)) r.Resources.get<AudioSamples>().Dirty = true;
    r.store<AudioEmitter>(e, std::move(value));
}

void AssignVertexSample(state::Registry &r, state::Entity e, std::span<const uint32_t> vertices, const SampleClip &clip) {
    if (vertices.empty() || (clip.File.empty() && clip.Node == state::Null)) return;
    EditSamples(r, e, [&](VertexSamples &value) {
        for (const auto v : vertices) value.Clips[v] = clip;
    });
}

void RemoveVertexSamples(
    state::Registry &r, state::Entity e,
    std::span<const uint32_t> mesh_vertices
) {
    auto *vs = r.try_edit<VertexSamples>(e);
    if (!vs || mesh_vertices.empty()) return;
    size_t removed = 0;
    for (const uint32_t v : mesh_vertices) removed += vs->Clips.erase(v);
    if (!removed) return;
    auto &audio = r.Resources.get<AudioSamples>();
    const auto removed_hit = [&](const auto &hit) { return hit->Voice.Entity == e && hit->Voice.Vertex != InvalidOffset && !vs->Clips.contains(hit->Voice.Vertex); };
    for (const auto &hit : audio.Live->Live)
        if (removed_hit(hit)) hit->Finished.store(true);
    if (audio.Live->Preview && removed_hit(audio.Live->Preview)) audio.Preview();
    if (vs->Clips.empty()) r.remove<VertexSamples>(e);
    else r.patch<VertexSamples>(e);
}

namespace {

float ModalOutGain(const state::Registry &r, state::Entity e, float scale) {
    const auto *gain = r.try_get<const ModalGain>(e);
    return ModalControls(r).ModalLevel * (gain ? gain->Value : 1.f) * std::pow(scale, -2.f);
}

void SetModalOutGain(const state::Registry &r, ModalBank &b, uint32_t slot, state::Entity e) {
    const auto &modes = r.get<const ModalModes>(e);
    std::atomic_ref{b.OutGain[slot]}.store(ModalOutGain(r, e, UniformScaleRatio(r, e, modes)), std::memory_order_relaxed);
}

float WorldMeanScale(const state::Registry &r, state::Entity e) {
    const auto *world = WorldTransformOf(r, e);
    return world ? MeanScale(AxisScale(*world)) : 1.f;
}

// The world volume in m^3 inside the object's drawn surface, or zero when the surface is open.
double EnclosedVolume(const state::Registry &r, state::Entity e) {
    const auto *inst = r.try_get<const ObjectGeometry>(e);
    const auto *owner = inst ? TryRecordOf(r, inst->Entity) : nullptr;
    if (!owner || !HasDrawnSurface(*owner)) return 0.0;
    const auto mesh = GetMesh(r, inst->Entity);
    if (!mesh.HasClosedSurface()) return 0.0;
    const auto vertices = mesh.VertexValues();
    const auto triangles = mesh.TriangleVertices();
    const auto live = r.Resources.get<const MeshStore>().Arenas().Triangles.LiveWords(owner->TriangleData);
    // Sum block totals in block order for a repeatable result.
    std::vector<double> volumes(live.size() / MeshElementBlockWords);
    ParallelFor(uint32_t(volumes.size()), [&](uint32_t block) {
        for (auto w = block * MeshElementBlockWords; w < (block + 1u) * MeshElementBlockWords; ++w) {
            for (auto bits = live[w]; bits; bits &= bits - 1u) {
                const auto corners = triangles.TriangleAtHandle(w * 32u + uint32_t(std::countr_zero(bits)));
                const numeric::dvec3 a{vertices[corners[0]].Position}, b{vertices[corners[1]].Position}, c{vertices[corners[2]].Position};
                volumes[block] += Dot(a, Cross(b, c)) / 6.0;
            }
        }
    });
    const double scale = WorldMeanScale(r, e);
    return std::abs(std::ranges::fold_left(volumes, 0.0, std::plus{})) * scale * scale * scale;
}

// The displaced air volume in m^3 for the recoil-filter corner.
double DisplacedVolume(double enclosed, double mass, const AcousticMaterialProperties *props) {
    if (enclosed > 0) return enclosed;
    return props && props->Density > 0 && mass > 0 ? mass / props->Density : 0.0;
}

double VolumeEquivalentRadius(double volume) { return std::cbrt(3.0 * volume / (4.0 * std::numbers::pi)); }

// Under uniform scaling, d' = alpha/2 + (d - alpha/2)/scale^2 and T60 = ln(1000)/d'.
// Zero T60 marks an undamped, muted mode.
void RetuneModalObject(const state::Registry &r, ModalBank &b, uint32_t slot, state::Entity e) {
    const auto &modes = r.get<const ModalModes>(e);
    const auto mode_count = modes.Freqs.size();
    if (mode_count == 0) return;

    const float scale = UniformScaleRatio(r, e, modes);
    const auto *tuning = r.try_get<const ModalTuning>(e);
    const float fundamental = tuning ? tuning->FundamentalFreq.value_or(0.f) : 0.f;
    const float freq_ratio = (fundamental > 0 && modes.Freqs.front() > 0 ? fundamental / modes.Freqs.front() : 1.f) / scale;
    const float t60_scale = tuning ? tuning->T60Scale : 1.f;
    std::optional<double> alpha;
    if (const auto *mat = r.try_get<const AcousticMaterial>(e)) alpha = mat->Properties.Alpha;

    const auto *dynamics = r.try_get<const ContactDynamics>(e);
    const auto *motion = r.try_get<const PhysicsMotion>(e);
    const bool sized = motion && IsAuthoritativeDynamicBody(*motion);
    const double mass = dynamics ? dynamics->Mass * (sized ? 1.0 : double(scale) * double(scale) * double(scale)) : 0.0;
    b.RigidInvMass[slot] = mass > 0 ? float(1.0 / mass) : 0.f;
    const auto *mat = r.try_get<const AcousticMaterial>(e);
    b.EnclosedVolume[slot] = EnclosedVolume(r, e);
    const double volume = DisplacedVolume(b.EnclosedVolume[slot], mass, mat ? &mat->Properties : nullptr);
    const auto recoil = sized && mass > 0 ? RecoilObjectFilter(VolumeEquivalentRadius(volume), volume, b.SampleRate) : RecoilFilter{};
    b.RadiatorB0[slot] = recoil.RadB0;
    b.AirB0[slot] = recoil.AirB0;
    b.AirB1[slot] = recoil.AirB1;
    b.AirB2[slot] = recoil.AirB2;
    b.RecoilA1[slot] = recoil.A1;
    b.RecoilA2[slot] = recoil.A2;

    std::vector<float> freqs(mode_count), t60s(mode_count);
    for (size_t k = 0; k < mode_count; ++k) {
        freqs[k] = modes.Freqs[k] * freq_ratio;
        const float t60 = modes.T60s[k];
        if (t60 <= 0) {
            t60s[k] = 0;
            continue;
        }
        float d = Ln1000 / t60;
        if (alpha) d = float(*alpha / 2) + (d - float(*alpha / 2)) / (scale * scale);
        t60s[k] = t60_scale * Ln1000 / std::max(d, 1e-9f);
    }
    TuneModalObject(b, slot, freqs, t60s, scale);
    std::atomic_ref{b.OutGain[slot]}.store(ModalOutGain(r, e, scale), std::memory_order_relaxed);
    b.RetunedWorldScale[slot] = WorldMeanScale(r, e);
}

void RebuildModalBank(state::Registry &r) {
    auto &m = r.Resources.get<ModalAudio>();

    ModalBank next{.SampleRate = float(DeviceSampleRate(r))};
    for (const auto [e, modes] : r.view<const ModalModes>().each()) {
        if (!IsModalSounding(r, e)) continue;
        const auto slot = AddModalObject(next, e, modes);
        RetuneModalObject(r, next, slot, e);
    }
    InstallModalBank(m, next);
    r.Resources.get<AudioSamples>().Dirty = true;
}

// Mean curvature in 1/m for an equivalent sphere of equal mass and density, or zero for an immovable body.
double SphereEquivalentCurvature(double density, double inv_mass) { return std::cbrt(4.0 * std::numbers::pi / 3.0 * density * inv_mass); }

// When present, force is the measured contact impulse.
struct PhysicsStrike {
    vec3 Direction; // node-local contact direction
    vec3 Point; // World-space point for curvature evaluation
    state::Entity GeometryEntity;
    state::Entity SurfaceEntity;
    Impactor Impactor;
    float NominalArea; // Shared area in m², zero for point or edge contact
    float CombinedRoughness; // RMS asperity heights combined in quadrature, in meters
    uint32_t ResultantIndex;
};

std::optional<ModalEvent> MakeImpact(state::Registry &r, const ModalBank &bank, state::Entity e, uint32_t excitable_index, float force, float contact_speed, std::optional<PhysicsStrike> physics = std::nullopt) {
    const auto slot = FindModalObject(bank, e);
    if (!slot) return {};

    const auto &modes = r.get<const ModalModes>(e);
    if (excitable_index >= modes.Positions.size() || (!physics && excitable_index >= modes.Vertices.size())) return {};
    const vec3 dir = physics ? Normalize(physics->Direction) : ExciteDirection(r, e, modes.Vertices[excitable_index]);

    const auto *cd = r.try_get<const ContactDynamics>(e);
    const auto *mat = r.try_get<const AcousticMaterial>(e);
    double tau = 1e-4;
    float click_amp = 0;
    ClickFilter click{};
    if (cd && mat) {
        Impactor imp;
        if (physics) {
            imp = physics->Impactor;
        } else {
            const auto *striker_ptr = r.try_get<const Striker>(state::Document);
            imp = StrikerImpactor(striker_ptr ? *striker_ptr : Striker{});
        }
        const vec3 strike_point = physics ? physics->Point : TransformPoint(*WorldTransformOf(r, e), modes.Positions[excitable_index]);
        const double curvature = SurfaceCurvature(r, physics ? physics->GeometryEntity : e, strike_point).value_or(0.0);
        const auto &elastic = MaterialOf(r, physics ? physics->SurfaceEntity : e, e);
        const float scale_ratio = UniformScaleRatio(r, e, modes);
        const double roughness = physics ? physics->CombinedRoughness : SurfaceRoughnessOf(r, e);
        tau = EstimateContactTime(*cd, physics ? physics->ResultantIndex : excitable_index, dir, contact_speed, elastic, curvature, physics ? physics->NominalArea : 0.f, imp, scale_ratio, roughness);
        const double volume = DisplacedVolume(bank.EnclosedVolume[*slot], cd->Mass, &mat->Properties);
        const double radius = volume > 0 ? VolumeEquivalentRadius(volume) : double(bank.RadiantRadius[*slot] * scale_ratio);
        click = RecoilClickFilter(radius, volume, cd->Mass, bank.SampleRate);
        const double impulse = physics ? double(force) : ReducedContactMass(*cd, excitable_index, dir, imp) * std::abs(double(contact_speed));
        click_amp = float(impulse * bank.SampleRate);
    }
    const auto step = float(1.0 / (tau * bank.SampleRate));
    return ModalEvent{
        .Kind = ModalEventKind::Impact,
        .Object = *slot,
        .ExPos = excitable_index,
        .Jx = dir.x * force,
        .Jy = dir.y * force,
        .Jz = dir.z * force,
        .PulseStep = step,
        .AccelAmp = click_amp,
        .ClickB0 = click.B0,
        .ClickA1 = click.A1,
        .ClickA2 = click.A2,
    };
}
std::optional<ModalEvent> MakeImpact(state::Registry &r, const ModalBank &bank, state::Entity target, const AudioStrike &hit) {
    const auto *modes = r.try_get<const ModalModes>(target);
    if (!modes) return {};
    const auto index = FindSoundVertexIndex(modes->Vertices, hit.Vertex);
    return index ? MakeImpact(r, bank, target, *index, hit.Force, hit.ContactSpeed) : std::nullopt;
}
} // namespace

// Render the timeline on a separate bank so export leaves live voices untouched.
std::expected<ClipView, std::string> RenderModalPerformance(state::Registry &r, state::Entity e, std::span<const AudioStrike> strikes, double start, uint64_t frames, uint32_t rate) {
    const auto *modes = r.try_get<const ModalModes>(e);
    constexpr auto unplayable = "A recorded modal performance has no playable model";
    if (!modes || modes->Freqs.empty() || !frames || !rate) return std::unexpected{unplayable};
    ModalBank bank{.SampleRate = float(rate)};
    RetuneModalObject(r, bank, AddModalObject(bank, e, *modes), e);
    std::vector<ScheduledImpact> events;
    for (const auto &hit : strikes) {
        const auto event = MakeImpact(r, bank, e, hit);
        if (!event) return std::unexpected{std::format("The modal impact point at vertex {} is unavailable", hit.Vertex)};
        events.push_back({AudioFrame(hit.Seconds, rate) - AudioFrame(start, rate), e, *event});
    }
    if (events.empty()) return std::unexpected{unplayable};
    std::ranges::stable_sort(events, {}, &ScheduledImpact::Frame);

    ModalAudio audio;
    const auto &live = r.Resources.get<const ModalAudio>();
    audio.ClickGain.store(live.ClickGain.load());
    audio.MaxImpacts.store(live.MaxImpacts.load());
    InstallModalBank(audio, bank);
    auto result = std::make_shared<ClipMedia>();
    result->Rate = rate;
    result->Channels = 1;
    std::array<float, AudioBlock> block;
    constexpr auto failed = "Failed to store the rendered modal performance";
    for (uint64_t at = 0; at < frames; at += AudioBlock) {
        const auto count = uint32_t(std::min<uint64_t>(frames - at, AudioBlock));
        block.fill(0.f);
        RenderPerformance(audio, block.data(), count, int64_t(at), events);
        if (!result->Append(std::span{block}.first(count))) return std::unexpected{failed};
    }
    if (!result->Prepare()) return std::unexpected{failed};
    return ClipView{std::move(result), {0, frames}};
}

struct AudioChanges {
    state::DirtySet ModalGain, ModalTuning, ModalSoundControls;
    state::DirtySet SoundVerticesDerivation, ContactReportingDerivation, ContactDynamicsDerivation, ModelRescaleEdit;
    state::DirtySet Mix;
    state::DirtySet Edits; // Nodes appended by edits since the last gesture closed
    // Retain destroyed identities until ApplyCompletedModalSolves processes them.
    state::DirtySet Modes, Samples;
};

bool IsSolving(const state::Registry &r, state::Entity e) {
    return std::ranges::any_of(r.Resources.get<const ModalSolveJobs>().Jobs, [e](const auto &job) { return job->Entity == e; });
}

// Discard pending results even if the worker finishes before its next cancellation checkpoint.
void CancelModalSolves(state::Registry &r, state::Entity e) {
    for (const auto &job : r.Resources.get<ModalSolveJobs>().Jobs) {
        if (job->Entity == e) job->Work.RequestCancel();
    }
    project::DiscardPostedModel(e);
}

namespace {
// Compare masses at the baked scale of the previous solve.
AcousticMaterialProperties EffectiveModalMaterial(AcousticMaterialProperties props, const ModalEigenSummary &summary, double solve_mass, const PhysicsMotion *motion) {
    if (!motion || !IsAuthoritativeDynamicBody(*motion) || solve_mass <= 0 || summary.SolvedMaterial.Density <= 0 || props.Density <= 0) return props;
    const double rho_eff = summary.SolvedMaterial.Density * double(motion->Mass.value_or(DefaultMass)) / solve_mass;
    props.YoungModulus *= rho_eff / props.Density;
    props.Density = rho_eff;
    return props;
}

AcousticMaterialProperties EffectiveModalMaterial(const state::Registry &r, state::Entity e, const ModalEigenSummary &summary) {
    const auto *mat = r.try_get<const AcousticMaterial>(e);
    const auto *mp = r.try_get<const MassProperties>(e);
    return EffectiveModalMaterial(mat ? mat->Properties : summary.SolvedMaterial, summary, mp ? mp->Mass : 0.0, r.try_get<const PhysicsMotion>(e));
}

// Returns empty when the material edit changes Poisson ratio.
std::optional<ModalModes> RescaledModes(const ModalEigenSummary &summary, const ModalModes &modes, const AcousticMaterialProperties &props, const ModalSolveSettings &settings) {
    std::optional<float> fundamental;
    if (!modes.Freqs.empty() && modes.OriginalFundamentalFreq > 0 && modes.Freqs.front() != modes.OriginalFundamentalFreq) fundamental = modes.Freqs.front();
    auto config = settings.Solve.Modal;
    config.FundamentalFreq = fundamental;
    return modal::RescaleModes(summary, modes, props, config);
}

void RescaleModalObject(state::Registry &r, state::Entity e) {
    const auto &modes = r.get<const ModalModes>(e);
    const auto &summary = r.get<const ModalEigenSummary>(e);
    const auto *settings = r.try_get<const ModalSolveSettings>(e);
    auto rescaled = RescaledModes(summary, modes, EffectiveModalMaterial(r, e, summary), settings ? *settings : ModalSolveSettings{});
    if (rescaled && *rescaled != modes) r.emplace_or_replace<ModalModes>(e, std::move(*rescaled));
}

void HashCombine(size_t &seed, const auto &...values) {
    const auto combine = [&](const auto &value) {
        seed ^= std::hash<std::remove_cvref_t<decltype(value)>>{}(value) + 0x9e3779b97f4a7c15 + (seed << 6) + (seed >> 2);
    };
    (combine(values), ...);
}

size_t HashOperatorInputs(std::span<const vec3> positions, std::span<const uint32_t> triangle_indices, const ModalSolveSettings &settings) {
    const auto bytes = [](const auto &v) { return std::string_view{reinterpret_cast<const char *>(v.data()), v.size() * sizeof(v[0])}; };
    const std::hash<std::string_view> hash;
    size_t seed = hash(bytes(positions));
    HashCombine(seed, hash(bytes(triangle_indices)), settings.Discretization);
    if (settings.Discretization == fastfem::Discretization::Tet10) {
        const auto &tet = settings.Solve.Tetrahedralization;
        HashCombine(seed, settings.Solve.SurfaceSimplificationRatio, tet.Refinement);
        if (tet.Refinement == fastfem::TetRefinement::QualityAndResolution) HashCombine(seed, settings.Solve.Resolution);
        for (const auto &hole : tet.Holes) HashCombine(seed, hole.x, hole.y, hole.z);
    } else {
        const auto &finite = settings.Solve.FiniteCell;
        HashCombine(seed, settings.Solve.Resolution);
        HashCombine(seed, finite.CutDepth, finite.FictitiousScale, finite.PaddingCells, finite.GridOffsetCells.x, finite.GridOffsetCells.y, finite.GridOffsetCells.z);
    }
    return seed;
}

size_t HashModalConfig(const fastfem::SolverConfig &config) {
    size_t seed{};
    HashCombine(seed, config.MinModeFreq, config.MaxModeFreq, config.NumModes, config.NumFemModes, config.Tolerance, config.MaxRestarts, config.FundamentalFreq);
    return seed;
}

std::vector<uint32_t> DesiredSolveVertices(const state::Registry &r, state::Entity e, const ModalSolveSettings &settings, uint32_t num_vertices) {
    if (!num_vertices) return {};
    if (settings.Points == ImpactPoints::Automatic) {
        const uint32_t count = std::clamp(settings.NumVertices, 1u, num_vertices);
        return iota_view{0u, count} | transform([&](uint32_t i) { return uint32_t(uint64_t(i) * num_vertices / count); }) | to<std::vector>();
    }
    const auto mesh_entity = GetMeshEntity(r, e);
    const auto mesh = GetMesh(r, mesh_entity);
    std::vector<uint32_t> ordinals;
    const auto add = [&](uint32_t handle) {
        if (mesh.vertices().contains({handle})) ordinals.push_back(mesh.VertexOrdinal({handle}));
    };
    if (settings.Points == ImpactPoints::SelectedVertices) {
        for (auto v : SelectedSoundVertices(r, mesh_entity)) add(v);
    } else if (settings.Points == ImpactPoints::SampleVertices) {
        if (const auto *samples = r.try_get<const VertexSamples>(e))
            for (auto v : std::views::keys(samples->Clips)) add(v);
    } else if (const auto *modes = r.try_get<const ModalModes>(e)) {
        for (auto v : modes->Vertices) add(v);
    }
    return ordinals;
}

std::vector<uint32_t> UniqueSampleTriangles(std::span<const std::array<uint32_t, 3>> triangles) {
    struct Candidate {
        std::array<uint32_t, 3> Key, Winding;
    };
    std::vector<Candidate> candidates;
    candidates.reserve(triangles.size());
    for (const auto &winding : triangles) {
        if (winding[0] == winding[1] || winding[1] == winding[2] || winding[2] == winding[0]) continue;
        auto key = winding;
        std::ranges::sort(key);
        candidates.emplace_back(key, winding);
    }
    std::ranges::sort(candidates, {}, &Candidate::Key);
    const auto duplicates = std::ranges::unique(candidates, {}, &Candidate::Key);
    candidates.erase(duplicates.begin(), duplicates.end());

    std::vector<uint32_t> out;
    out.reserve(candidates.size() * 3);
    for (const auto &c : candidates) out.insert(out.end(), c.Winding.begin(), c.Winding.end());
    return out;
}

// Empty when the excitation vertices are too few or too clustered to span the surface.
std::vector<uint32_t> SampleSurfaceTriangles(std::span<const uint32_t> triangle_indices, uint32_t vertex_count, std::span<const uint32_t> excitation_vertices) {
    if (excitation_vertices.size() < 3 || triangle_indices.size() < 3) return {};

    std::vector<uint32_t> row_start(vertex_count + 1, 0);
    for (const auto v : triangle_indices) row_start[v + 1] += 2;
    for (uint32_t v = 0; v < vertex_count; ++v) row_start[v + 1] += row_start[v];
    std::vector<uint32_t> neighbors(row_start.back());
    auto fill = row_start;
    for (size_t i = 0; i + 2 < triangle_indices.size(); i += 3) {
        const std::array tri{triangle_indices[i], triangle_indices[i + 1], triangle_indices[i + 2]};
        for (uint32_t k = 0; k < 3; ++k) {
            neighbors[fill[tri[k]]++] = tri[(k + 1) % 3];
            neighbors[fill[tri[k]]++] = tri[(k + 2) % 3];
        }
    }

    static constexpr uint32_t Unlabelled{~0u};
    std::vector<uint32_t> label(vertex_count, Unlabelled), queue;
    queue.reserve(vertex_count);
    for (uint32_t s = 0; s < excitation_vertices.size(); ++s) {
        if (const auto v = excitation_vertices[s]; v < vertex_count && label[v] == Unlabelled) {
            label[v] = s;
            queue.push_back(v);
        }
    }
    for (size_t head = 0; head < queue.size(); ++head) {
        const auto v = queue[head];
        for (auto i = row_start[v]; i < row_start[v + 1]; ++i) {
            if (const auto n = neighbors[i]; label[n] == Unlabelled) {
                label[n] = label[v];
                queue.push_back(n);
            }
        }
    }

    std::vector<std::array<uint32_t, 3>> collapsed;
    for (size_t i = 0; i + 2 < triangle_indices.size(); i += 3) {
        const std::array winding{label[triangle_indices[i]], label[triangle_indices[i + 1]], label[triangle_indices[i + 2]]};
        if (std::ranges::contains(winding, Unlabelled)) continue;
        collapsed.push_back(winding);
    }
    return UniqueSampleTriangles(collapsed);
}

// Return excitation vertices in solve sample order.
std::vector<uint32_t> CompactExcitationVertices(std::span<const uint32_t> vertices, std::span<const uint32_t> sample_point_of) {
    std::vector<uint32_t> out;
    out.reserve(sample_point_of.empty() ? 0 : sample_point_of.back() + 1);
    for (uint32_t i = 0; i < vertices.size() && i < sample_point_of.size(); ++i) {
        if (sample_point_of[i] == out.size()) out.push_back(vertices[i]);
    }
    return out;
}

std::vector<uint32_t> RelabelSampleTriangles(std::span<const uint32_t> triangles, std::span<const uint32_t> sample_point_of) {
    if (sample_point_of.empty()) return {};
    std::vector<std::array<uint32_t, 3>> relabelled;
    relabelled.reserve(triangles.size() / 3);
    for (size_t i = 0; i + 2 < triangles.size(); i += 3) {
        relabelled.push_back({sample_point_of[triangles[i]], sample_point_of[triangles[i + 1]], sample_point_of[triangles[i + 2]]});
    }
    return UniqueSampleTriangles(relabelled);
}

} // namespace

SolveInputs BuildSolveInputs(const state::Registry &r, state::Entity e, state::Entity mesh_entity, const ModalSolveSettings &settings) {
    const auto &mesh = GetMesh(r, mesh_entity);
    const uint32_t num_vertices = mesh.VertexCount();
    const vec3 node_scale = AxisScale(*WorldTransformOf(r, e));
    const auto &meshes = r.Resources.get<const MeshStore>();
    const auto &pipelines = GetMeshPipelines(r);
    auto positions = OrdinalPositions(meshes, pipelines, std::array{mesh.GetStoreId()}).front();
    for (auto &position : positions) position = position * node_scale;
    auto triangle_indices = OrdinalTriangles(meshes, pipelines, std::array{mesh.GetStoreId()}).front();
    const auto operator_hash = HashOperatorInputs(positions, triangle_indices, settings);
    return {
        std::move(positions), std::move(triangle_indices), DesiredSolveVertices(r, e, settings, num_vertices), settings.Solve,
        settings.Discretization, node_scale, operator_hash, HashModalConfig(settings.Solve.Modal)
    };
}

bool ModalModelStale(const state::Registry &r, state::Entity e, const SolveInputs &inputs, const AcousticMaterial &material) {
    const auto *summary = r.try_get<const ModalEigenSummary>(e);
    if (!summary) return true;
    if (summary->OperatorHash != inputs.OperatorHash || summary->ModalConfigHash != inputs.ModalConfigHash) return true;
    // Compare against the prior solve request because coincident tet points produce one sample point.
    if (inputs.Vertices != summary->SolvedVertices) return true;
    return material.Properties.PoissonRatio != summary->SolvedMaterial.PoissonRatio;
}

void LaunchModalSolve(state::Registry &r, state::Entity e, const ModalSolveSettings &settings, const AcousticMaterial &material) {
    if (!r.valid(e) || IsSolving(r, e)) return;
    const auto *inst = r.try_get<const ObjectGeometry>(e);
    if (!inst || !TryGetMesh(r, inst->Entity)) return;
    auto inputs = BuildSolveInputs(r, e, inst->Entity, settings);
    if (inputs.Vertices.empty()) return action::Fail(r, "No mesh vertices available for the selected impact points");
    if (const auto *samples = r.try_get<const VertexSamples>(e); !inputs.Config.Modal.FundamentalFreq && samples && !samples->Clips.empty()) {
        const auto active = samples->Clips.find(ActiveMeshVertex(r, inst->Entity));
        const auto &clip = (active != samples->Clips.end() ? active : samples->Clips.begin())->second;
        if (const auto view = r.Resources.get<AudioSamples>().Resolve(clip)) {
            const auto rate = view.Media->Rate;
            inputs.Config.Modal.FundamentalFreq = EstimateFundamentalFrequency(ComputeFft(view.Onset(true), rate), rate);
            inputs.ModalConfigHash = HashModalConfig(inputs.Config.Modal);
        }
    }
    if (r.all_of<ModalModes>(e) && !ModalModelStale(r, e, inputs, material)) return;
    auto excite_positions = inputs.Vertices | transform([&](uint32_t v) { return inputs.Positions[v]; }) | to<std::vector<vec3>>();
    fastfem::ModeBasis warm_basis;
    if (const auto &warm = r.Resources.get<const ModalWarmStart>(); inputs.Discretization == fastfem::Discretization::Tet10 && warm.Basis && warm.OperatorHash == inputs.OperatorHash) warm_basis = warm.Basis;
    const auto mesh = GetMesh(r, inst->Entity);
    auto handles = inputs.Vertices | transform([&](uint32_t v) { return *mesh.VertexAt(v); }) | to<std::vector>();
    auto work = [handles = std::move(handles), inputs = std::move(inputs), material_props = material.Properties, excite_positions = std::move(excite_positions), warm_basis = std::move(warm_basis)](fastfem::SolveMonitor &monitor) mutable -> ModalGenerationResult {
        // Use the original mesh for sample triangulation before simplification.
        auto sample_triangles = SampleSurfaceTriangles(inputs.TriangleIndices, uint32_t(inputs.Positions.size()), inputs.Vertices);
        auto result = modal::SolveSurfaceModes(
            inputs.Positions, inputs.TriangleIndices, material_props, excite_positions, inputs.NodeScale,
            inputs.Discretization, inputs.Config,
            {.SeedBasis = warm_basis ? &warm_basis : nullptr, .KeepBasis = inputs.Discretization == fastfem::Discretization::Tet10}, &monitor
        );
        if (!result) {
            std::println(stderr, "Modal solve failed: {}.", result.error());
            return {};
        }
        result->Modes.Vertices = CompactExcitationVertices(handles, result->SamplePointOfExcitation);
        result->Modes.Indices = RelabelSampleTriangles(sample_triangles, result->SamplePointOfExcitation);
        result->Modes.BakedScale = inputs.NodeScale;
        result->Summary.SolvedVertices = std::move(inputs.Vertices);
        result->Summary.OperatorHash = inputs.OperatorHash;
        result->Summary.ModalConfigHash = inputs.ModalConfigHash;
        monitor.Stage.store(fastfem::SolveStage::Finalizing, std::memory_order_relaxed);
        if (result->Modes.Freqs.empty()) return {};
        monitor.Stage.store(fastfem::SolveStage::Complete, std::memory_order_relaxed);
        return {ModalModelData{std::move(result->Modes), result->Mass, std::move(result->Tetrahedra), std::move(result->Summary)}, {inputs.OperatorHash, std::move(result->Basis)}};
    };
    r.Resources.get<ModalSolveJobs>().Jobs.push_back(std::make_shared<ModalSolveJob>(e, Job<ModalGenerationResult, fastfem::SolveMonitor>{GetName(r, e), std::move(work)}, graph::AppendedNodes(r, inst->Entity)));
}

bool HasPendingModalSolves(const state::Registry &r) { return !r.Resources.get<const ModalSolveJobs>().Jobs.empty(); }

void CancelModalSolves(state::Registry &r) {
    if (auto *jobs = r.Resources.find<ModalSolveJobs>()) Reset(*jobs, r);
}

void RegisterAudioComponentHandlers(state::Registry &r) {
    // Allocate once because ProcessAudio reads these resources concurrently.
    r.Resources.emplace<ModalWarmStart>();
    r.Resources.emplace<ModalSolveJobs>();
    r.Resources.emplace<AudioOutputConfig>();
    r.Resources.emplace<AudioDeviceInfo>();

    auto &changes = r.Resources.emplace<AudioChanges>();
    changes.ModalGain.bind(r).on<ModalGain>(On::Update);
    changes.ModalTuning.bind(r).on<ModalTuning>(On::Update);
    changes.ModalSoundControls.bind(r).on<ModalSoundControls>(On::Create | On::Update);
    changes.Modes.bind(r, state::Clearing::Explicit).on<ModalModes>(On::Create | On::Update | On::Destroy);
    changes.Samples.bind(r, state::Clearing::Explicit).on<VertexSamples>(On::Create | On::Update | On::Destroy).on<AudioEmitter>(On::Create | On::Destroy).on<AudioStrike>(On::Update | On::Destroy);
    r.on_destroy<AudioStrike, [](state::Registry &r, state::Entity e) {
        auto &audio = r.Resources.get<AudioSamples>();
        audio.Monitored.erase(e);
        audio.NextStrikeOrder.reset();
    }>();
    changes.Edits.bind(r, state::Clearing::Explicit).on<graph::AppendedNode>(On::Create);
    changes.SoundVerticesDerivation.bind(r)
        .on<VertexSamples>(On::Create | On::Update | On::Destroy)
        .on<::ModalModes>(On::Create | On::Update | On::Destroy);
    changes.ContactReportingDerivation.bind(r).on<VertexSamples>(On::Create | On::Destroy).on<PhysicsBodyHandle>(On::Create | On::Destroy).on<SceneParent>(On::Create | On::Update | On::Destroy);
    changes.ContactDynamicsDerivation.bind(r)
        .on<MassProperties>(On::Create | On::Update | On::Destroy)
        .on<::ModalModes>(On::Create | On::Update | On::Destroy);
    changes.ModelRescaleEdit.bind(r)
        .on<AcousticMaterial>(On::Create | On::Update)
        .on<PhysicsMotion>(On::Create | On::Update | On::Destroy);
    changes.Mix.bind(r).on<AudioOutputMix>(On::Create | On::Update);
    RegisterSurfaceContactHandlers(r);
}

void ReconcileOutputDevice(state::Registry &r, AudioDeviceResource &res) {
    if (!ReconcileAudioDevice(res, r.Resources.get<AudioDeviceInfo>(), r.Resources.get<const AudioOutputConfig>())) return;
    r.Resources.get<AudioSamples>().Reposition = true;
    ApplyAudioMix(res, r.get<const AudioOutputMix>(state::Document));
    r.Resources.get<ModalAudio>().RenderPool.SetWorkgroup(res.RenderWorkgroup);
}

namespace {
void DropModalModel(state::Registry &r, state::Entity e) {
    r.remove<ModalModes, ModalGain, ModalTuning, MassProperties, ModalEigenSummary>(e);
    if (const auto *settings = r.try_get<const ModalSolveSettings>(e); settings && settings->Points == ImpactPoints::ExistingModelPoints)
        r.patch<ModalSolveSettings>(e, [&](auto &s) { s.Points = DefaultModalSettings(r, e).Points; });
    const auto mesh = GetMeshEntity(r, e);
    if (const auto *tets = r.try_get<const TetBuffers>(mesh)) {
        for (const auto &[other, geometry] : r.view<const ObjectGeometry>().each())
            if (geometry.Entity == mesh && r.all_of<ModalModes>(other)) return;
        r.Resources.get<MeshStore>().ReleaseTets(*tets);
        r.remove<TetBuffers>(mesh);
    }
}

bool StrikesMesh(const state::Registry &r, const AudioStrike &hit, state::Entity mesh_entity) {
    const auto *geometry = r.try_get<const ObjectGeometry>(StrikeTarget(r, hit));
    return geometry && geometry->Entity == mesh_entity;
}

// Return the vertices that the mesh's active vertex, its recorded strikes and the sounds of its objects name, in ascending order.
std::vector<uint32_t> NamedSoundVertices(const state::Registry &r, state::Entity mesh_entity) {
    std::vector<uint32_t> named;
    if (const auto *active = r.try_get<const MeshActiveVertex>(mesh_entity)) named.push_back(active->Handle);
    for (const auto e : ObjectsDrawing(r, std::array{mesh_entity})) {
        if (const auto *impacts = r.try_get<const RealImpactVertices>(e)) named.append_range(impacts->Vertices);
        if (const auto *samples = r.try_get<const VertexSamples>(e)) named.append_range(std::views::keys(samples->Clips));
        if (const auto *modes = r.try_get<const ModalModes>(e)) named.append_range(modes->Vertices);
    }
    for (const auto &[_, hit] : r.view<const AudioStrike>().each())
        if (StrikesMesh(r, hit, mesh_entity)) named.push_back(hit.Vertex);
    std::erase(named, InvalidOffset);
    SortUnique(named);
    return named;
}

// Return the named sound vertices that the listed nodes remove.
// A vertex missing from the displayed mesh for another reason, such as a graph change or the timeline, can return.
std::vector<uint32_t> DeletedSoundVertices(state::Registry &r, state::Entity mesh_entity, std::span<const state::Entity> nodes) {
    const auto mesh = TryGetMesh(r, mesh_entity);
    if (!mesh || nodes.empty()) return {};
    auto missing = NamedSoundVertices(r, mesh_entity);
    std::erase_if(missing, [&](uint32_t v) { return mesh->vertices().contains({v}); });
    if (missing.empty()) return {};
    return graph::RemovedVertices(r, mesh_entity, nodes, missing);
}

// Drop the listed vertices, in ascending order, from the stored components that name them.
void DropSoundVertices(state::Registry &r, state::Entity e, std::span<const uint32_t> vertices) {
    const auto deleted = [&](uint32_t vertex) { return std::ranges::binary_search(vertices, vertex); };
    if (const auto *impacts = r.try_get<const RealImpactVertices>(e); impacts && std::ranges::any_of(impacts->Vertices, deleted)) {
        r.patch<RealImpactVertices>(e, [&](auto &i) { std::ranges::replace_if(i.Vertices, deleted, InvalidOffset); });
    }
    RemoveVertexSamples(r, e, vertices);
    const auto *modes = r.try_get<const ModalModes>(e);
    if (!modes || std::ranges::none_of(modes->Vertices, deleted)) return;

    const auto kept = iota_view{0u, uint32_t(modes->Vertices.size())} | filter([&](uint32_t i) { return !deleted(modes->Vertices[i]); }) | to<std::vector>();
    if (kept.empty()) return DropModalModel(r, e);
    r.patch<ModalModes>(e, [&](auto &m) { KeepSamplePoints(m, kept); });
    if (r.all_of<ModalEigenSummary>(e)) r.patch<ModalEigenSummary>(e, [&](auto &summary) { KeepSamplePoints(summary.Shapes, kept); });
}

// Drop the listed vertices, in ascending order, from the mesh's active vertex, its recorded strikes and the sounds of its objects.
void DropMeshSoundVertices(state::Registry &r, state::Entity mesh_entity, std::span<const uint32_t> vertices) {
    if (vertices.empty()) return;
    for (const auto e : ObjectsDrawing(r, std::array{mesh_entity})) DropSoundVertices(r, e, vertices);
    if (const auto *active = r.try_get<const MeshActiveVertex>(mesh_entity); active && std::ranges::binary_search(vertices, active->Handle)) r.remove<MeshActiveVertex>(mesh_entity);
    std::vector<state::Entity> strikes;
    for (const auto &[id, hit] : r.view<const AudioStrike>().each()) {
        if (!std::ranges::binary_search(vertices, hit.Vertex) || !StrikesMesh(r, hit, mesh_entity)) continue;
        strikes.push_back(id);
        if (hit.Modal) r.Resources.get<AudioSamples>().Reposition = true;
    }
    r.destroy(strikes);
}

// Drop the sounds and the active vertex of meshes whose generator an edit gave another topology, and on the meshes that read them. The new vertices take the handles of the old ones.
void DropRegeneratedSounds(state::Registry &r) {
    for (const auto node : r.view<const graph::StartParameters>()) {
        const auto meshes = graph::WithReaders(r, graph::MeshesUsing(r, graph::GraphOf(r, node)));
        const auto objects = ObjectsDrawing(r, meshes);
        const bool sounds = std::ranges::any_of(objects, [&](state::Entity e) { return r.all_of<ModalSolveSettings>(e); }) || std::ranges::any_of(meshes, [&](state::Entity mesh_entity) { return !NamedSoundVertices(r, mesh_entity).empty(); });
        if (!sounds || !graph::TopologyEdited(r, node)) continue;
        for (const auto e : objects) CancelModalSolves(r, e);
        for (const auto mesh_entity : meshes) DropMeshSoundVertices(r, mesh_entity, NamedSoundVertices(r, mesh_entity));
    }
}
} // namespace

void ApplyCompletedModalSolves(state::Registry &r, EventPass pass) {
    if (!r.Resources.find<ModalSolveJobs>()) return;
    auto &changes = r.Resources.get<AudioChanges>();
    auto &solve_jobs = r.Resources.get<ModalSolveJobs>().Jobs;
    for (auto it = solve_jobs.begin(); it != solve_jobs.end();) {
        auto &job = **it;
        auto result = job.Work.Poll();
        if (!result) {
            ++it;
            continue;
        }
        if (!job.Work.Cancelled()) {
            // The warm-start slot is derived state.
            if (result->WarmStart.Basis) r.Resources.get<ModalWarmStart>() = std::move(result->WarmStart);
            if (!result->Model) std::println(stderr, "Modal model computation failed.");
            else if (r.valid(job.Entity) && r.all_of<ModalSolveSettings>(job.Entity)) {
                auto path = SaveModalModelFile(r.Resources.get<project::Assets>(), *result->Model);
                if (path) action::Post(action::audio::ApplyModalModel{job.Entity, std::move(*path), std::make_unique<std::vector<state::Entity>>(std::move(job.Appended))});
                else action::Fail(r, path.error());
            }
        }
        it = solve_jobs.erase(it);
    }
    if (pass != EventPass::Restore) {
        // Inherit modes from the base entity.
        for (const auto e : changes.ModelRescaleEdit) {
            if (!r.valid(e) || !r.stores<::ModalModes>(e) || !r.all_of<ModalEigenSummary>(e)) continue;
            RescaleModalObject(r, e);
        }
    }
    // Later previews of an open gesture can bring a removed vertex back.
    if (!r.Resources.get<const FrameState>().GestureOpen) {
        if (pass != EventPass::Restore) {
            DropRegeneratedSounds(r);
            for (const auto node : changes.Edits) {
                if (!r.valid(node) || !r.all_of<graph::AppendedNode>(node)) continue;
                for (const auto mesh_entity : graph::MeshesUsing(r, graph::GraphOf(r, node))) DropMeshSoundVertices(r, mesh_entity, DeletedSoundVertices(r, mesh_entity, std::array{node}));
            }
        }
        changes.Edits.clear();
        r.clear<graph::StartParameters>();
    }
    auto &audio = r.Resources.get<AudioSamples>();
    if (!changes.Samples.empty() || !changes.Modes.empty()) audio.Dirty = true;
    for (const auto e : changes.SoundVerticesDerivation) {
        const auto *samples = r.try_get<const VertexSamples>(e);
        const auto *modes = r.try_get<const ModalModes>(e);
        const auto *current = r.try_get<const SoundVertices>(e);
        auto &meshes = r.Resources.get<MeshStore>();
        const auto count = samples ? uint32_t(samples->Clips.size()) : 0u;
        // Level, trim and file edits leave the pick list intact.
        if (current && !changes.Modes.contains(e) && current->SampleCount == count &&
            (!samples || std::ranges::equal(meshes.Arenas().SoundVertices.Get(current->Vertices).first(count), std::views::keys(samples->Clips)))) continue;

        std::vector<uint32_t> vertices;
        if (samples) vertices.append_range(std::views::keys(samples->Clips));
        if (modes) {
            std::unordered_set<uint32_t> seen(vertices.begin(), vertices.end());
            for (auto vertex : modes->Vertices)
                if (seen.insert(vertex).second) vertices.push_back(vertex);
        }
        if (vertices.empty()) r.remove<SoundVertices>(e);
        else {
            if (current) meshes.ReleaseSoundVertices({current->Vertices});
            r.emplace_or_replace<SoundVertices>(e, SoundVertices{meshes.AllocateSoundVertices(vertices), count});
        }
    }
    // Derive from the body's sound models.
    {
        const auto owning_body = [&r](state::Entity e) { return FindAncestorIf(r, e, [&r](state::Entity node) { return r.all_of<PhysicsBodyHandle>(node); }); };
        std::vector<state::Entity> bodies;
        const auto add_owners = [&](state::Entity e) {
            if (!r.valid(e)) return;
            if (const auto body = owning_body(e); body != state::Null) bodies.push_back(body);
            if (r.all_of<PhysicsBodyHandle>(e)) {
                if (const auto outer = owning_body(ParentOrNull(r, e)); outer != state::Null) bodies.push_back(outer);
            }
        };
        for (const auto e : changes.ContactReportingDerivation) add_owners(e);
        for (const auto e : changes.Modes) add_owners(e);
        SortUnique(bodies);
        const auto sounds = [&r](this auto &self, state::Entity node) -> bool {
            if (r.all_of<VertexSamples>(node) || IsModalSounding(r, node)) return true;
            bool found = false;
            const auto visit = [&](state::Entity child) { found = found || (!r.all_of<PhysicsBodyHandle>(child) && self(child)); };
            for (const auto child : Children{&r, node}) visit(child);
            ForEachPlacedRoot(r, node, visit);
            return found;
        };
        for (const auto body : bodies) {
            if (!sounds(body)) r.remove<ReportContacts>(body);
            else if (!r.all_of<ReportContacts>(body)) {
                r.emplace<ReportContacts>(body);
                // Previously baked frames can lack impacts for this body.
                physics::InvalidateCache(r);
            }
        }
    }
    for (const auto e : changes.ContactDynamicsDerivation) UpdateContactDynamics(r, e);
    bool device_rate_changed = false;
    if (auto *res = r.Resources.find<AudioDeviceResource>()) {
        const auto &info = r.Resources.get<const AudioDeviceInfo>();
        const uint32_t prev_rate = info.SampleRate;
        ReconcileOutputDevice(r, *res);
        device_rate_changed = info.SampleRate != prev_rate;
        for (const auto e : changes.Mix) {
            if (!r.all_of<AudioOutputMix>(e)) continue;
            const auto &mix = r.get<const AudioOutputMix>(e);
            if (res->Started != mix.On) r.Resources.get<AudioSamples>().Reposition = true;
            ApplyAudioMix(*res, mix);
        }
    }

    const auto &modal_tracker = changes.Modes;
    if (!modal_tracker.empty() || device_rate_changed) {
        for (const auto e : modal_tracker) {
            const auto *modes = r.try_get<const ::ModalModes>(e);
            if (!modes || r.BaseOf(e) != state::Null) continue;
            if (!r.all_of<ModalTuning>(e)) r.emplace<ModalTuning>(e);
            if (!r.all_of<ModalGain>(e)) r.emplace<ModalGain>(e);
            if (!r.all_of<ModalSolveSettings>(e)) r.emplace<ModalSolveSettings>(e, DefaultModalSettings(r, e));
            if (!r.all_of<AcousticMaterial>(e)) r.emplace<AcousticMaterial>(e, materials::acoustic::All.front());
        }
        auto &m = r.Resources.get<ModalAudio>();
        // Rebuild the bank after deletion because new block entities can already reuse deleted indices.
        bool rebuild = std::ranges::any_of(LiveBank(m).Entities, [&](state::Entity e) { return !r.valid(e); });
        for (const auto e : modal_tracker) {
            if (rebuild) break;
            const auto *modes = r.valid(e) ? r.try_get<const ::ModalModes>(e) : nullptr;
            const bool active = IsModalSounding(r, e);
            const auto slot = FindModalObject(LiveBank(m), e);
            if (!active && !slot) continue;
            if (active && slot && SetModalObjectShapes(LiveBank(m), *slot, *modes)) RetuneModalObject(r, LiveBank(m), *slot, e);
            else rebuild = true;
        }
        if (rebuild) {
            RebuildModalBank(r);
        } else if (device_rate_changed) {
            LiveBank(m).SampleRate = float(DeviceSampleRate(r));
            for (uint32_t slot = 0; slot < uint32_t(LiveBank(m).Entities.size()); ++slot) RetuneModalObject(r, LiveBank(m), slot, LiveBank(m).Entities[slot]);
        }
    }
    {
        auto &m = r.Resources.get<ModalAudio>();
        auto &bank = LiveBank(m);
        for (const auto e : changes.ModalGain) {
            if (auto slot = FindModalObject(bank, e)) SetModalOutGain(r, bank, *slot, e);
        }
        for (const auto e : changes.ModalTuning) {
            if (auto slot = FindModalObject(bank, e)) RetuneModalObject(r, bank, *slot, e);
        }
        for (const auto e : changes.ModalSoundControls) {
            const auto &controls = r.get<const ModalSoundControls>(e);
            m.ClickGain.store(controls.ClickGain, std::memory_order_relaxed);
            m.MaxImpacts.store(controls.MaxImpacts, std::memory_order_relaxed);
            // Size the pool on the main thread because audio callbacks cannot start threads.
            const auto *device = r.Resources.find<const AudioDeviceResource>();
            m.RenderPool.SetSize(controls.RenderThreads);
            m.RenderPool.SetWorkgroup(device ? device->RenderWorkgroup : nullptr);
            for (uint32_t slot = 0; slot < uint32_t(bank.Entities.size()); ++slot) SetModalOutGain(r, bank, slot, bank.Entities[slot]);
        }
        changes.Modes.clear();
        changes.Samples.clear();
    }
}

void UpdateModalPlacement(state::Registry &r) {
    auto *m = r.Resources.find<ModalAudio>();
    if (!m) return;
    auto &bank = LiveBank(*m);
    const bool moved = !r.Resources.get<const SceneChanges>().WorldTransform.empty();
    const auto &reshaped = r.Resources.get<const MeshChanges>().Geometry;
    if (moved || !reshaped.empty()) {
        for (uint32_t slot = 0; slot < uint32_t(bank.Entities.size()); ++slot) {
            const auto e = bank.Entities[slot];
            const auto *geometry = r.try_get<const ObjectGeometry>(e);
            if (WorldMeanScale(r, e) != bank.RetunedWorldScale[slot] || (geometry && reshaped.contains(geometry->Entity))) RetuneModalObject(r, bank, slot, e);
        }
    }
    // Publish camera attenuation here because the audio thread cannot read the registry.
    const auto *device = r.Resources.find<AudioDeviceResource>();
    if (!device) return;
    const auto listener = ListenerPosition(r);
    if (listener && (moved || bank.GainListener != *listener)) UpdateListenerGains(r, bank, *listener);
}

state::Entity StrikeTarget(const state::Registry &r, const AudioStrike &hit) {
    if (!r.valid(hit.Owner)) return state::Null;
    if (hit.Node == InvalidOffset) return hit.Owner;
    const auto *placed = r.try_get<const PlacedEntities>(hit.Owner);
    if (!placed || hit.Node >= placed->Nodes.size()) return state::Null;
    const auto &block = r.BlockAt(placed->First);
    return hit.Placement < block.Count ? r.BlockEntity(block, hit.Node, hit.Placement) : state::Null;
}

namespace {
void PrepareSound(state::Registry &r, const SampleClip &clip) {
    if (clip.Node != state::Null) return; // Graph outputs are prepared once, regardless of how many strikes use them.
    const auto group = RealImpact::SampleGroupFromKey(clip.File);
    if (!group) return graph::PrepareClip(r, clip);
    auto &file = r.Resources.get<AudioSamples>().Files[{clip.File, {}}];
    file.Use = AudioSamples::File::Scene;
    if (!file.Media) LoadImpacts(r, group->first, group->second);
}

StereoGain Balance(const state::Registry &r, const SoundVoice &voice, const ViewCamera *listener) {
    const auto *world = r.valid(voice.Entity) ? WorldTransformOf(r, voice.Entity) : nullptr;
    if (!world) return {0, 0};
    const auto *emitter = voice.Vertex == InvalidOffset ? r.try_get<const AudioEmitter>(voice.Entity) : nullptr;
    const float gain = emitter ? float(std::max(0., emitter->Gain)) : 1.f;
    if (!voice.Spatial) return {gain, gain};
    vec3 point = world->P;
    if (voice.Vertex != InvalidOffset) {
        const auto vertex = PosedVertex(r, voice.Entity, voice.Vertex);
        if (!vertex) return {0, 0};
        point = TransformPoint(*world, *vertex);
    }
    float distance_gain = gain, pan = 0.f;
    if (listener) {
        const auto delta = point - listener->Position();
        if (Length(delta) > 0.f) pan = std::clamp(Dot(Normalize(delta), listener->Orientation * vec3{1, 0, 0}), -1.f, 1.f);
        distance_gain /= std::max(1.f, Distance(world->P, listener->Position()));
    }
    return {distance_gain * std::sqrt(.5f * (1 - pan)), distance_gain * std::sqrt(.5f * (1 + pan))};
}
} // namespace

std::vector<SceneStrike> SceneStrikes(const state::Registry &r, state::Entity scene) {
    const auto animation = r.get<const Animations>(state::Document).Active;
    std::vector<SceneStrike> strikes;
    for (const auto &[id, hit] : r.view<const AudioStrike>().each()) {
        if (hit.Animation != animation) continue;
        const auto target = StrikeTarget(r, hit);
        if (target != state::Null && InScene(r, target, scene)) strikes.push_back({id, target, INFINITY});
    }
    std::ranges::sort(strikes, {}, [&](const SceneStrike &s) { return r.get<const AudioStrike>(s.Event).TimeOrder(); });
    std::map<state::Entity, SceneStrike *> last;
    for (auto &strike : strikes) {
        const auto &hit = r.get<const AudioStrike>(strike.Event);
        if (hit.Modal) continue;
        if (auto *previous = std::exchange(last[strike.Target], &strike)) previous->Until = hit.Seconds;
    }
    return strikes;
}

namespace {
std::shared_ptr<const SceneSchedule> BuildSchedule(state::Registry &r, AudioSamples &audio) {
    const auto &stage = audio.Current;
    const auto frame = [&](double seconds) { return AudioFrame(seconds, stage.Rate); };
    auto schedule = std::make_shared<SceneSchedule>();
    audio.Paths.clear();
    for (auto &[_, file] : audio.Files)
        if (file.Use == AudioSamples::File::Scene) file.Use = AudioSamples::File::Unused;
    for (const auto &[_, samples] : r.view<const VertexSamples>(state::Stored).each()) {
        for (const auto &[__, clip] : samples.Clips) PrepareSound(r, clip);
    }
    const auto add = [&](state::Entity e, uint32_t vertex, const AudioEmitter &sound) {
        PrepareSound(r, sound.Clip);
        const auto clip = audio.Resolve(sound.Clip);
        if (!clip || !InScene(r, e, stage.Scene)) return;
        const auto interval = ScheduleSound(sound, clip.Duration(), stage.Start, stage.Stop);
        if (!(interval.Start < interval.Stop) || interval.Stop <= stage.Start) return;
        schedule->Cues.push_back({clip, e, vertex, sound.Spatial, interval.Loop, {}, frame(interval.Start), frame(interval.Stop), interval.Offset * clip.Media->Rate});
    };
    for (const auto &[e, sound] : r.view<const AudioEmitter>().each()) add(e, InvalidOffset, sound);
    for (const auto &[id, target, until] : SceneStrikes(r, stage.Scene)) {
        if (audio.Monitored.contains(id)) continue;
        const auto &hit = r.get<const AudioStrike>(id);
        if (!hit.Modal) {
            if (until > hit.Seconds) add(target, hit.Vertex, hit.Sound(until));
            continue;
        }
        if (const auto event = MakeImpact(r, LiveBank(r.Resources.get<ModalAudio>()), target, hit))
            schedule->Impacts.push_back({frame(hit.Seconds), target, *event});
    }
    schedule->Index();
    std::erase_if(audio.Files, [](const auto &entry) { return entry.second.Use == AudioSamples::File::Unused; });
    audio.Dirty = false;
    return schedule;
}

void UpdateAudioContacts(state::Registry &r, ModalAudio &modal, AudioSamples &audio) {
    if (auto *contacts = r.Resources.find<PhysicsContactImpacts>(); contacts && !contacts->Events.empty()) {
        const auto &controls = ModalControls(r);
        const auto shown = ShownScenes(r);
        for (const auto &c : contacts->Events) {
            if (c.Speed < controls.MinContactSpeed) continue;
            if (!std::ranges::any_of(shown, [&](auto scene) { return InScene(r, c.Entity, scene) && InScene(r, c.Other, scene); })) continue;
            const auto target = NearestNodeWith(r, c.ColliderEntity, c.Entity, [&](state::Entity e) { return r.any_of<VertexSamples, ModalModes>(e); });
            const auto *world = WorldTransformOf(r, target);
            if (!world) continue;
            std::optional<uint32_t> modal_point;
            if (r.all_of<VertexSamples, SoundVertices>(target)) {
                // Compare posed positions in world space, including nonuniform scale.
                const auto vertices = r.Resources.get<const MeshStore>().Arenas().SoundVertices.Get(r.get<const SoundVertices>(target).Vertices);
                auto nearest = InvalidOffset;
                float best = std::numeric_limits<float>::max();
                for (auto v : vertices) {
                    const auto p = PosedVertex(r, target, v);
                    if (!p) continue;
                    const auto d = TransformPoint(*world, *p) - c.Point;
                    const float d2 = Dot(d, d);
                    if (d2 < best) {
                        best = d2;
                        nearest = v;
                    }
                }
                const auto point = StrikePointAt(r, target, nearest);
                if (point.Sample && !point.Modal) {
                    audio.Attacks.push_back({.Owner = target, .Vertex = nearest, .Clip = *point.Sample});
                    continue;
                }
                modal_point = point.ModalIndex;
            }
            if (!IsModalSounding(r, target)) continue;
            const auto own = ResolveContactNodes(r, c.ColliderEntity, c.Entity);
            const auto &modes = r.get<const ModalModes>(target);
            const auto &wt = *world;
            const auto local_dir = InverseTransformDir(wt, c.Direction);
            const auto sample_point = modal_point ? *modal_point : NearestSamplePoint(modes.Positions, InverseTransformPoint(wt, c.Point));
            if (PeakModalDrive(modes, sample_point, UnitOrZero(local_dir) * c.Impulse) < controls.MinContactExcitation) continue;
            const auto other = ResolveContactNodes(r, c.OtherColliderEntity, c.Other);
            const auto &other_props = MaterialOf(r, other.Surface, other.Model);
            const auto other_curvature = SurfaceCurvature(r, other.Geometry, c.Point);
            const Impactor impactor{
                .Material = other_props,
                .Curvature = other_curvature.value_or(SphereEquivalentCurvature(other_props.Density, c.OtherInvMass)),
                .InvMass = c.OtherInvMass,
            };
            const auto resultant_point = NearestSamplePoint(modes.Positions, InverseTransformPoint(wt, c.ResultantPoint));
            const float own_rq = SurfaceRoughnessOf(r, own.Surface), other_rq = SurfaceRoughnessOf(r, other.Surface);
            const float pair_roughness = std::sqrt(own_rq * own_rq + other_rq * other_rq);
            const PhysicsStrike strike{local_dir, c.Point, own.Geometry, own.Surface, impactor, c.NominalArea, pair_roughness, resultant_point};
            if (const auto event = MakeImpact(r, LiveBank(modal), target, sample_point, c.Impulse, c.Speed, strike)) EnqueueModalEvent(modal, *event);
        }
        contacts->Events.clear();
    }
    // Update edited surfaces before publishing persistent contacts.
    SurfaceUpdateContacts(r);
}
} // namespace

namespace {
SoundVoice PreviewVoice(const state::Registry &r, state::Entity entity, uint32_t vertex) {
    if (!r.valid(entity)) return {};
    const auto &audio = r.Resources.get<const AudioSamples>();
    if (vertex != UINT32_MAX) {
        if (const auto *samples = r.try_get<const VertexSamples>(entity))
            if (const auto it = samples->Clips.find(vertex); it != samples->Clips.end()) return {audio.Resolve(it->second), entity, vertex};
    } else if (const auto *clip = r.try_get<const graph::Clip>(entity)) {
        auto source = graph::ClipSource(r, entity);
        source.Range = source.Range.Slice(clip->Range);
        return {.Clip = std::move(source), .Entity = entity, .Spatial = false, .Loop = clip->Loop};
    } else if (const auto *sound = r.try_get<const AudioEmitter>(entity)) {
        return {.Clip = audio.Resolve(sound->Clip), .Entity = entity, .Spatial = sound->Spatial, .Loop = sound->Loops()};
    }
    return {};
}

// Preserve the playhead across live range, level and loop edits.
void RefreshPreview(const state::Registry &r, AudioSamples &audio) {
    const auto *preview = audio.Live->Preview.get();
    if (!preview || preview->Finished.load()) return;
    const auto &old = preview->Voice;
    auto voice = PreviewVoice(r, old.Entity, old.Vertex);
    const auto &view = voice.Clip;
    if (!view || view.Media != old.Clip.Media) return audio.Preview();
    if (old.Loop == voice.Loop && old.Spatial == voice.Spatial && old.Clip.Range == view.Range && old.Clip.Level == view.Level) return;
    const auto at = old.Clip.Range.First + preview->Frame.load();
    const auto offset = at >= view.Range.First && at < *view.Range.End ? at - view.Range.First : 0;
    audio.Preview(std::move(voice), offset);
}
} // namespace

void SetAudioPreview(state::Registry &r, state::Entity entity, uint32_t vertex) {
    r.Resources.get<AudioSamples>().Preview(PreviewVoice(r, entity, vertex));
}

void UpdateSceneAudio(state::Registry &r, EventPass pass) {
    auto *modal = r.Resources.find<ModalAudio>();
    if (!modal) return;
    auto &audio = r.Resources.get<AudioSamples>();
    RefreshPreview(r, audio);
    const auto &range = r.get<const TimelineRange>(state::Document);
    const auto &play = r.get<const TimelinePlayback>(state::Document);
    const auto animation = r.get<const Animations>(state::Document).Active;
    const auto scene = ActingScene(r);
    const auto rate = DeviceSampleRate(r);
    const auto *device = r.Resources.find<AudioDeviceResource>();
    const bool realtime = device && device->Started;
    const bool playing = play.Playing && !play.Reverse;
    // The first display tick can already be past the playhead. The device still needs the entire first interval.
    const bool starting = realtime && playing && !audio.Playing && pass != EventPass::Restore;
    const double now = ((starting ? play.PlayStartFrame : play.CurrentFrame) - 1.) / range.Fps;
    const double start = (range.StartFrame - 1.) / range.Fps, stop = range.EndFrame / range.Fps;
    const auto prior = std::exchange(audio.Current, {scene, animation, rate, start, stop});
    const bool switched = rate != prior.Rate || animation != prior.Animation || scene != prior.Scene;
    const bool seek = std::exchange(audio.Reposition, false) || pass == EventPass::Restore || switched || playing != audio.Playing ||
        now < audio.LastTime || now - audio.LastTime > std::max(.25, 2. / range.Fps) || (!playing && now != audio.LastTime);
    const auto frame = [rate](double t) { return AudioFrame(t, rate); };
    const auto *controls = r.try_get<const ModalSoundControls>(state::Document);
    audio.SampleGain.store(controls ? controls->SampleGain : 1.f);
    if (pass == EventPass::Restore) {
        audio.Dirty = true;
        audio.Attacks.clear();
        audio.NextStrikeOrder.reset();
    }
    if (seek && !audio.Monitored.empty()) {
        audio.Monitored.clear();
        audio.Dirty = true;
    }
    const auto &changes = r.Resources.get<const SceneChanges>();
    const bool membership = !changes.Membership.empty() || !changes.Hierarchy.empty();
    const bool rebuild = audio.Dirty || membership || switched || start != prior.Start || stop != prior.Stop;
    audio.Playing = playing;
    audio.LastTime = now;
    const auto balance = [&](const SceneMix &mix) {
        if (mix.Live.empty() && (!mix.Schedule || mix.Schedule->Cues.empty())) return;
        const auto viewport = FindActiveViewport(r);
        const auto view = viewport == state::Null ? std::nullopt : std::optional{ViewCameraOf(r, viewport)};
        const auto update = [&](const SoundVoice &cue) { std::atomic_ref{cue.Gain}.store(Balance(r, cue, view ? &*view : nullptr), std::memory_order_relaxed); };
        if (mix.Schedule) mix.Schedule->Visit(frame(now), frame(now + .25), [&](const SoundVoice &cue) {
            update(cue);
            if (cue.Clip.Media->Pages) cue.Clip.Prefetch(cue.PositionAt(frame(now), rate), cue.Loop);
        });
        for (const auto &hit : mix.Live) update(hit->Voice);
    };
    const auto expired = [&](const auto &hit) {
        const auto e = hit->Voice.Entity;
        return hit->Finished.load() || !r.valid(e) || (membership && !InScene(r, e, scene));
    };
    const auto copy_mix = [&] { return std::make_unique<SceneMix>(*audio.Live); };
    auto mix = rebuild || seek ? copy_mix() : nullptr;
    if (rebuild) mix->Schedule = BuildSchedule(r, audio);
    const bool bodies_changed = rebuild && audio.Live->Schedule && mix->Schedule->Bodies != audio.Live->Schedule->Bodies;
    if (seek || bodies_changed) {
        audio.Clock.Presented.store({});
        SeekScene(*mix, *modal, frame(now), playing, realtime);
    }
    // A seek discards earlier modal events. Queue this frame's contacts after that boundary.
    UpdateAudioContacts(r, *modal, audio);
    if (!mix) {
        if (audio.Attacks.empty() && !std::ranges::any_of(audio.Live->Live, expired)) return balance(*audio.Live);
        mix = copy_mix();
    }
    if (pass == EventPass::Restore) mix->Preview.reset();
    if (seek) mix->Live.clear();
    else std::erase_if(mix->Live, expired);
    for (const auto &attack : audio.Attacks) {
        const auto target = StrikeTarget(r, attack);
        if (target == state::Null) continue;
        if (attack.Modal) {
            if (const auto event = MakeImpact(r, LiveBank(*modal), target, attack)) EnqueueModalEvent(*modal, *event);
            continue;
        }
        std::erase_if(mix->Live, [&](const auto &hit) { return hit->Voice.Entity == target; });
        const auto clip = audio.Resolve(attack.Clip);
        if (!clip) continue;
        clip.Prefetch();
        auto hit = std::make_shared<LiveSound>();
        hit->Voice = {clip, target, attack.Vertex};
        mix->Live.push_back(std::move(hit));
    }
    audio.Attacks.clear();
    balance(*mix);
    audio.Install(std::move(mix));
}

void InitAudioSystem(state::Registry &r) {
    // A second call would connect every tracker twice.
    if (r.Resources.find<ModalAudio>()) return;
    r.Resources.emplace<ModalAudio>();
    r.Resources.emplace<AudioGraphRender>();
    r.Resources.emplace<MonitorLimiter>();
    RegisterAudioComponentHandlers(r);
}

void DeinitAudioSystem(state::Registry &r) {
    r.Resources.erase<AudioGraphRender>();
    r.Resources.erase<ModalAudio>();
}

void RemoveModalModel(state::Registry &r, state::Entity e) {
    CancelModalSolves(r, e);
    DropModalModel(r, e);
}

void ApplyModalModel(state::Registry &r, state::Entity e, const fs::path &path, std::span<const state::Entity> appended) {
    if (!r.valid(e) || !r.all_of<ObjectGeometry>(e)) {
        std::println(stderr, "Modal model target entity is gone, skipping {}.", path.string());
        return;
    }
    auto data = LoadModalModelFile(project::ResolveAsset(r, path));
    if (!data) {
        action::Fail(r, data.error());
        return;
    }
    const auto mesh_entity = r.get<const ObjectGeometry>(e).Entity;
    const auto *mat = r.try_get<const AcousticMaterial>(e);
    if (const auto props = EffectiveModalMaterial(mat ? mat->Properties : data->Summary.SolvedMaterial, data->Summary, data->Mass.Mass, r.try_get<const PhysicsMotion>(e));
        props != data->Summary.SolvedMaterial) {
        const auto *settings = r.try_get<const ModalSolveSettings>(e);
        if (auto rescaled = RescaledModes(data->Summary, data->Modes, props, settings ? *settings : ModalSolveSettings{})) data->Modes = std::move(*rescaled);
    }
    r.emplace_or_replace<MassProperties>(e, data->Mass);
    r.emplace_or_replace<ModalModes>(e, std::move(data->Modes));
    r.emplace_or_replace<ModalEigenSummary>(e, std::move(data->Summary));
    auto &meshes = r.Resources.get<MeshStore>();
    if (const auto *existing = r.try_get<const TetBuffers>(mesh_entity)) meshes.ReleaseTets(*existing);
    r.emplace_or_replace<TetBuffers>(mesh_entity, meshes.AllocateTets(data->Tets.Positions, data->Tets.EdgeIndices));
    // Edits can delete solved vertices during the solve.
    auto nodes = graph::AppendedNodes(r, mesh_entity);
    std::erase_if(nodes, [&](state::Entity node) { return std::ranges::contains(appended, node); });
    DropSoundVertices(r, e, DeletedSoundVertices(r, mesh_entity, nodes));
}
