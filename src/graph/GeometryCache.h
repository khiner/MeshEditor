#pragma once

#include "graph/Graph.h"
#include "graph/PlacementEdit.h"
#include "mesh/MeshCreate.h"
#include "usd/Scene.h"

namespace graph {
struct CacheSource {
    const std::string &Path;
    const usd::GeometrySamples &Samples;
    const usd::SceneMesh *Mesh{};
    const usd::PointInstancer *Instancer{};
};
inline void ForEachCacheSource(const usd::Scene &scene, auto visit) {
    for (const auto &[i, node] : std::views::enumerate(scene.Nodes)) {
        if (auto m = std::get_if<uint32_t>(&node.Content)) {
            const auto &mesh = scene.Meshes[*m];
            visit(i, CacheSource{mesh.Path, mesh.Samples, &mesh});
        } else if (auto pi = std::get_if<usd::PointInstancer>(&node.Content)) visit(i, CacheSource{node.Path, pi->Samples, nullptr, pi});
    }
}
struct CacheLink {
    std::string File, Prim;
    std::vector<usd::VariantChoice> Choices;
    double Origin{}, Rate{24};
    std::vector<double> Times;
    uint32_t Slot{UINT32_MAX};
    std::string PrototypePath;
    state::Entity Controller{state::Null};
    std::vector<PlacementEdit> Edits;
    bool PointsOnly{}, WidthsOnly{}, ClipsOnly{}, Deformed{};
    std::map<std::string, store::Hash128> Revision;
    std::vector<state::Entity> ClipOwners;
    void Refresh(const CacheSource &, const usd::StageTime &);
    double FrameAt(const GeometryCache &p, double t, double fps) const {
        return p.StartFrame + (t - Origin - p.SourceOffset) * fps / (Rate * p.Speed);
    }
};
// Time reads include frozen sources and follow the demanded nodes in cook order.
inline auto CacheNodes(const TimeReads &reads, const CookPlan &plan) {
    return reads.Time | std::views::filter([&](uint32_t n) { return plan.Nodes[n].Kind == KindOf<GeometryCache>; }) | std::views::transform([&](uint32_t n) { return plan.Nodes[n].Entity; });
}

struct CacheReaders {
    struct Reader {
        std::string Path;
        std::vector<usd::VariantChoice> Choices;
        std::map<std::string, store::Hash128> Revision;
        usd::Stage Stage;
        std::vector<state::Entity> ClipOwners;
        struct Binding {
            size_t Count{};
            std::optional<ArmatureDeformData> Deform;
            std::optional<MorphTargetData> Morph;
        };
        std::map<std::string, Binding> Bindings;
        struct InstanceSample {
            std::string Prim;
            double Time;
            std::optional<double> Base;
            CacheInterpolation Mode;
            std::vector<PlacementEdit> Edits;
            usd::PointInstancer Data;
        };
        std::optional<InstanceSample> Instances;
        std::string Asset;
        std::optional<bool> Held;
    };
    struct File {
        uint64_t Inode{}, Size{};
        int64_t Modified{}, Changed{};
        store::Hash128 Hash{};
    };
    std::map<std::string, File> Files;
    std::vector<Reader> Open;
    std::map<state::Entity, SubdivisionRules> Rules;
    uint32_t Reading{};
    std::map<state::Entity, std::string> Errors;
};
// A cook samples each open stage once per interpolation setting. Controls and files
// can change between cooks, so invalidate the validation and stage cursor on exit.
struct CacheReadBatch {
    CacheReaders &Readers;
    explicit CacheReadBatch(CacheReaders &readers) : Readers{readers} { ++Readers.Reading; }
    ~CacheReadBatch() {
        if (--Readers.Reading) return;
        Readers.Rules.clear();
        for (auto &reader : Readers.Open) reader.Held.reset();
    }
};
std::expected<void, std::string> MakeCachesStatic(state::Registry &, std::span<const state::Entity>);
inline void Reset(CacheReaders &readers, state::Registry &) { readers = {}; }
// The hash of the file's bytes, computed again only for a changed file. Return none for an empty or unreadable file.
std::optional<store::Hash128> FileIdentity(state::Registry &, const std::filesystem::path &);
std::expected<void, std::string> CheckCache(state::Registry &, const CacheLink &, usd::Time time = {});
std::expected<CacheReaders::Reader *, std::string> OpenReader(state::Registry &, const CacheLink &, CacheInterpolation, usd::Time time = {});
std::expected<const usd::PointInstancer *, std::string> ReadInstances(state::Registry &, state::Entity node, double frame, std::optional<double> baseFrame = {});
std::map<std::string, store::Hash128> CacheRevision(state::Registry &, const usd::Stage &, const usd::Scene &);
state::Entity CacheController(const state::Registry &, state::Entity node);
bool CacheReadsTime(const state::Registry &, state::Entity node);
state::Entity SurfaceCache(const CookPlan &, uint32_t node);
bool ApplyCacheRules(const state::Registry &, const CookPlan &, uint32_t node, SubdivisionSurface &);
double CodeAt(const state::Registry &, state::Entity node, const CacheLink &, double frame);
// One-based source ordinals. A zero value marks a new point.
inline constexpr std::string_view CacheRow = ".cacheRow";
uint64_t CacheDomainHash(const MeshStore &, uint32_t id, Element);
// The fields that a cache node reads at a frame, without contents.
std::expected<std::vector<VoxelGrid>, std::string> FieldsAt(state::Registry &, state::Entity node, double frame);
// During playback, read the volumes of upcoming frames on workers.
void ReadVolumesAhead(state::Registry &);
// Return the grids with their contents and decode those that the volume store doesn't hold. Append a message per grid left out.
std::vector<VoxelGrid> ReadFields(state::Registry &, std::span<const VoxelGrid>, std::vector<std::string> &problems);
// Write the grids to a project file for a Source node, unless one holds them already.
std::expected<void, std::string> StoreVoxels(state::Registry &, std::span<VoxelGrid>);
// Decode the grids that the volume store doesn't hold. Fail for a file that changed since the grids were read.
std::expected<void, std::string> LoadVoxels(state::Registry &, std::span<const VoxelGrid>);
struct CacheSample {
    MeshSource Source;
    std::vector<std::string> Problems; // Fields left out of the source
    std::vector<int64_t> Ids;
    std::optional<SourceRefresh> Refreshed;
};
// With a live record, refresh matching topology in place. Otherwise supply a new source.
std::expected<CacheSample, std::string> ReadCache(state::Registry &, state::Entity node, double frame, std::optional<double> baseFrame = {}, uint32_t live = InvalidOffset, std::span<Vertex> cage = {});
} // namespace graph
