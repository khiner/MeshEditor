#pragma once

#include "graph/Graph.h"
#include "graph/PlacementEdit.h"
#include "mesh/GeometrySelection.h"
#include "mesh/MeshCreate.h"
#include "usd/Scene.h"

namespace graph {
struct CacheLink {
    std::string File, Prim;
    std::vector<usd::VariantChoice> Choices;
    double Origin{}, Rate{24};
    std::vector<double> Times;
    std::array<std::string, MeshStore::MaxUvSets> Texcoords{};
    uint32_t Slot{UINT32_MAX};
    std::string PrototypePath;
    state::Entity Controller{state::Null};
    std::vector<PlacementEdit> Edits;
    bool PointsOnly{}, WidthsOnly{}, Deformed{};
    std::map<std::string, store::Hash128> Revision;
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
inline void Reset(CacheReaders &readers, state::Registry &) { readers = {}; }
std::expected<void, std::string> CheckCache(state::Registry &, const CacheLink &);
std::expected<CacheReaders::Reader *, std::string> OpenReader(state::Registry &, const CacheLink &, CacheInterpolation);
std::expected<const usd::PointInstancer *, std::string> ReadInstances(state::Registry &, state::Entity node, double frame, std::optional<double> baseFrame = {});
std::map<std::string, store::Hash128> CacheRevision(state::Registry &, const usd::Stage &, const std::filesystem::path &);
state::Entity CacheController(const state::Registry &, state::Entity node);
bool CacheReadsTime(const state::Registry &, state::Entity node);
state::Entity SurfaceCache(const CookPlan &, uint32_t node);
bool ApplyCacheRules(const state::Registry &, const CookPlan &, uint32_t node, SubdivisionSurface &);
double CodeAt(const state::Registry &, state::Entity node, const CacheLink &, double frame);
// One-based source ordinals. A zero value marks a new point.
inline constexpr std::string_view CacheRow = ".cacheRow";
uint64_t CacheDomainHash(const MeshStore &, uint32_t id, Element);
struct CacheSample {
    MeshSource Source;
    std::vector<int64_t> Ids;
    std::optional<SourceRefresh> Refreshed;
};
// With a live record, refresh matching topology in place. Otherwise supply a new source.
std::expected<CacheSample, std::string> ReadCache(state::Registry &, state::Entity node, double frame, std::optional<double> baseFrame = {}, uint32_t live = InvalidOffset, std::span<Vertex> cage = {});
} // namespace graph
