#pragma once

#include "gpu/OpPoint.h"
#include "project/store/Hash.h"
#include "render/AdaptiveSurface.h"
#include "state/Entity.h"

#include <map>
#include <ranges>
#include <string>
#include <utility>

namespace state {
struct Registry;
}
struct RenderView;
struct SceneViewUBO;
struct Viewport;
std::string SurfaceDisplayStatus(const state::Registry &, state::Entity);

// Match SceneRow in Bindless.metal. Only changed rows occupy payload space.
// Keep the lookup and the rows in one allocation. Offsets count elements of T.
struct SurfaceOverrides {
    explicit SurfaceOverrides(mtl::BufferContext &ctx) : Data(ctx, 0) {}
    mtl::Buffer Data;
    uint32_t Count{};
    uint32_t Slot() const { return Data.UsedSize ? Data.Slot : InvalidSlot; }
    void Reset(uint32_t count) {
        Count = count;
        Data.SetUsedSize(0);
    }
    uint32_t Offset(uint32_t id) const { return Data.UsedSize && id < Count ? Data.GetSpan<uint32_t>()[id] : 0; }
    template<class T> static size_t Row(uint64_t bytes) { return (bytes + sizeof(T) - 1) / sizeof(T); }
    template<class T> const T *Find(uint32_t id) const {
        const auto offset = Offset(id);
        return offset ? Data.GetSpan<T>({offset, 1}).data() : nullptr;
    }
    template<class T> std::span<T> Override(uint32_t id, std::span<const T> source) {
        if (id >= Count) throw std::out_of_range("Surface row outside the view");
        if (!Data.UsedSize) std::ranges::fill(Data.SetCount<uint32_t>(Count), 0u);
        auto &entry = Data.GetMutableSpan<uint32_t>()[id];
        if (!entry) {
            const auto offset = Row<T>(Data.UsedSize);
            if (offset + source.size() > UINT32_MAX) throw std::length_error("Too many surface records");
            entry = uint32_t(offset);
            Data.Update(BytesOf(source), offset * sizeof(T));
        }
        return Data.GetMutableSpan<T>({Data.GetSpan<uint32_t>()[id], uint32_t(source.size())});
    }
};

// Each viewport owns the sampled geometry. Placements can share a cut while
// instance slots and primitive material routes stay scene-owned.
struct SurfaceFrame {
    struct HeightMap {
        uint64_t Texture;
        uint32_t Wrap, Component;
        bool Static;
        auto operator<=>(const HeightMap &) const = default;
    };
    struct Field {
        uint32_t Column, Source, Channel{InvalidOffset};
        bool Active{}, Finite{};
    };
    // All poses of a mesh read the same attributes and subdivision rules.
    struct MeshInput {
        store::Hash128 Topology{}, Materials{}, Cage{};
        uint64_t SurfaceRevision{}, PointRevision{}, Revision{}, Normal{};
        uint32_t StoreId{InvalidOffset}, NormalChannel{InvalidOffset}, Levels{}, FieldLevels{};
        float Precision{};
        bool Deforms{}, Finite{}, Mixed{}, Displaced{};
        std::vector<Field> Fields;
        std::vector<uint8_t> Forced;
        bool NeedsGrid() const { return Finite || Displaced; }
        bool SamplesFields() const { return std::ranges::any_of(Fields, &Field::Active); }
    };
    struct FieldAddress {
        OpAttributeRef Sample{};
        uint32_t Control{};
    };
    struct Key {
        state::Entity Mesh;
        uint32_t Pose;
        Key(state::Entity mesh, uint32_t pose = 0) : Mesh(mesh), Pose(pose) {}
        auto operator<=>(const Key &) const = default;
    };
    struct Draw : SurfacePartition {
        explicit Draw(std::shared_ptr<MeshInput> input = std::make_shared<MeshInput>()) : Input(std::move(input)) {}
        std::shared_ptr<MeshInput> Input;
        std::vector<FieldAddress> Addresses;
        auto Fields(this auto &self) { return std::views::zip(std::as_const(self.Input->Fields), self.Addresses); }
        store::Hash128 Positions{};
        Range Loose{}, VertexNormals{}, FaceNormals{};
        uint64_t FixedDomain{}, GeometryVersion{}, Layout{};
        uint32_t RecordId{InvalidOffset}, FirstPosition{InvalidOffset};
        std::vector<uint32_t> Slots, VertexSites;
        Range Clips{};
        uint32_t ClipCount{};
        Key Owner{state::Null}, Pose{state::Null};
        int Scale{};
        uint32_t NormalBase{}, NormalControl{}, HeightField{InvalidOffset}, HeightMaterial{InvalidOffset};
        uint32_t Height{InvalidOffset};
        HeightMap Image{};
        const char *Reduction{};
        uint32_t ReducedFace{InvalidOffset}, Bias{}, Methods{};
        SurfaceBuffers::Summary Cut;
        bool DirectHeight{}, ReuseGeometry{}, Project{};
        std::vector<uint8_t> Reserved;
        bool OverrideInstances() const { return FirstPosition != InvalidOffset || RecordId != Input->StoreId; }
        bool OverrideAttributes() const { return !Addresses.empty() || RecordId != Input->StoreId; }
    };
    explicit SurfaceFrame(mtl::BufferContext &ctx) : Output(ctx), Records(ctx), Rows(ctx), Instances(ctx), Indicators(ctx, 0), NormalInputs(ctx, 0) {}
    std::weak_ptr<mtl::ComputeChain> Pending;
    SurfaceBuffers Output;
    std::map<HeightMap, uint32_t> ImageTiles;
    uint64_t UploadRevision{};
    SurfaceOverrides Records, Rows, Instances;
    mtl::Buffer Indicators, NormalInputs;
    uint64_t Cook{}, Epoch{}, Version{}, LayoutVersion{}, PoseRevision{};
    bool Trace{}, Dense{}, Fixed{}, VertexNormals{}, FaceNormals{};
    vec2 Extent{};
    float Error{}, Near{};
    uint32_t Capacity{};
    uint64_t Allowance{}, Views{};
    bool CutValid{}, Extended{};
    std::map<Key, Draw> Draws;
    // The same compact rows index CPU consumers and the bindless mesh overrides.
    std::vector<const decltype(Draws)::value_type *> Published;
    const Draw *Sampled(uint32_t record, state::Entity mesh = state::Null) const;
    auto Poses(this auto &self, state::Entity mesh) {
        return std::ranges::subrange(self.Draws.lower_bound(mesh), self.Draws.upper_bound({mesh, InvalidOffset}));
    }
    auto &Geometry(this auto &self, auto &draw) { return draw.Owner.Mesh == state::Null ? draw : self.Draws.at(draw.Owner); }
    std::vector<state::Entity> EndpointOwners;
    std::optional<mtl::Buffer> MotionRefs;
    uint32_t MotionSlot() const { return MotionRefs && MotionRefs->UsedSize ? MotionRefs->Slot : InvalidSlot; }
    uint32_t DrawId(uint32_t slot, uint32_t mesh) const;
    uint64_t ExtraMeshlets{}, ExtraWireMeshlets{}, ExtraNodes{};
    uint32_t Depth{}, ShutterSamples{};
};

void SampleSurfaceDisplacement(state::Registry &, Viewport &, const SceneViewUBO &, mtl::ComputeChain &, std::span<const SurfaceDisplace>);
void PrepareSurfacePoses(state::Registry &, Viewport &, const SceneViewUBO &, std::span<const state::Entity> meshes);
// Only per-patch depths survive the planning pass. Poses of the same cage can
// split and merge during the shutter, so accumulate by mesh and verify the layout.
struct SurfaceShutter {
    struct Demand {
        store::Hash128 Topology;
        std::vector<uint32_t> Depths;
        uint32_t Poses{};
        store::Hash128 Cage{};
        std::vector<uint32_t> Steps, Required;
        bool Revisit{};
        std::vector<uint8_t> Methods, Forced;
    };
    std::map<state::Entity, Demand> Meshes;
    uint32_t Samples{};
    void Collect(const SurfaceFrame &);
    bool Resolve();
    bool Apply(state::Entity, const SurfaceFrame::Draw &, std::span<uint32_t>, bool &valid) const;
};
struct SurfaceView {
    SurfaceFrame *Endpoint{};
    std::span<const state::Entity> Moving{};
    uint32_t LensCount{};
    SurfaceShutter *Collect{};
    const SurfaceShutter *Common{};
};
void PrepareSurfaceFrame(state::Registry &, Viewport &, const RenderView &, SceneViewUBO &, SurfaceView = {});
using SurfaceCaches = std::map<state::Entity, state::Entity>;
bool SampleCachedMotion(state::Registry &, const SurfaceFrame &, SurfaceFrame &, const SurfaceCaches &, double frame, double base);
bool SampleSurfaceMotion(state::Registry &, const SurfaceFrame &current, SurfaceFrame &endpoint, std::span<const state::Entity> moving = {});
void BindSurfaceMotion(state::Registry &, Viewport &);
uint32_t SurfaceMotionSlot(const Viewport &);
