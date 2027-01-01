#include "graph/GeometryCache.h"
#include "File.h"
#include "Parallel.h"
#include "action/Errors.h"
#include "action/Nodes.h"
#include "animation/Clips.h"
#include "graph/Cook.h"
#include "project/Assets.h"
#include "state/Registry.h"
#include "timeline/Timeline.h"
#include "usd/AnimationImport.h"
#include "usd/Package.h"
#include "usd/SceneImport.h"
#include "usd/ValueClips.h"
#include "volume/VolumeEdit.h"

#include <atomic>
#include <fcntl.h>
#include <numeric>
#include <sstream>
#include <sys/stat.h>
#include <unistd.h>

namespace graph {
namespace {
using usd::PackageOf;

constexpr size_t VolumeIdentityBytes = 1u << 16;

bool IsVolumeFile(std::string_view file) { return file.ends_with(".vdb"); }
std::unexpected<std::string> Changed(std::string_view asset) { return std::unexpected{std::format("{} has changed. Reload to use this revision.", asset)}; }

// Hash all of a file's bytes in chunks, whose size is fixed so that the hash does not depend on the machine.
// Reading is faster than hashing a mapping, whose pages load one at a time.
std::optional<store::Hash128> HashFile(const std::filesystem::path &path, size_t size) {
    constexpr uint32_t ChunkBytes = 1u << 20;
    const int file = ::open(path.c_str(), O_RDONLY);
    if (file < 0) return {};
    std::vector<store::Hash128> hashes((size + ChunkBytes - 1u) / ChunkBytes);
    std::atomic<bool> failed{false};
    ParallelRuns(size, ChunkBytes, [&](uint32_t chunk, size_t first, size_t last) {
        const auto bytes = std::make_unique_for_overwrite<std::byte[]>(last - first);
        for (size_t at = first; at < last;) {
            const auto read = ::pread(file, &bytes[at - first], last - at, off_t(at));
            if (read <= 0) {
                failed = true;
                return;
            }
            at += size_t(read);
        }
        hashes[chunk] = store::HashBytes({bytes.get(), last - first});
    });
    ::close(file);
    if (failed) return {};
    hashes.push_back(HashOf(size));
    return store::HashBytes(std::as_bytes(std::span{hashes}));
}
} // namespace

// Volume files are identified by their size and both ends, which hold the writer's identifier and the last grid's values.
// Importing a sequence therefore doesn't read every frame.
std::optional<store::Hash128> FileIdentity(state::Registry &r, const std::filesystem::path &path) {
    struct stat s{};
    if (stat(path.c_str(), &s) || !S_ISREG(s.st_mode) || s.st_size <= 0) return {};
    const auto stamp = [](timespec t) { return int64_t(t.tv_sec) * 1000000000 + t.tv_nsec; };
    auto &f = r.Resources.get<CacheReaders>().Files[path.string()];
    const auto size = size_t(s.st_size);
    if (s.st_ino != f.Inode || size != f.Size || stamp(s.st_mtimespec) != f.Modified || stamp(s.st_ctimespec) != f.Changed) {
        const auto identity = [&] -> std::optional<store::Hash128> {
            if (!IsVolumeFile(path.native()) || size <= 2 * VolumeIdentityBytes) return HashFile(path, size);
            const auto mapped = File::Map(path);
            if (!mapped) return {};
            const auto bytes = mapped->Bytes;
            return HashOf(std::array{HashOf(size), store::HashBytes(bytes.first(VolumeIdentityBytes)), store::HashBytes(bytes.last(VolumeIdentityBytes))});
        }();
        if (!identity) return {};
        f = {s.st_ino, size, stamp(s.st_mtimespec), stamp(s.st_ctimespec), *identity};
    }
    return f.Hash;
}
std::map<std::string, store::Hash128> CacheRevision(state::Registry &r, const usd::Stage &stage, const usd::Scene &scene) {
    auto files = usd::CacheLayers(stage);
    // The reader already expanded the schedules. Include unopened files as well as sampled layers.
    for (const auto &[_, clips] : scene.Clips)
        for (const auto &set : clips.Sets)
            set.ForEachAsset([&](const auto &file) { files.insert(PackageOf(file)); });
    for (const auto &mesh : scene.Meshes)
        for (const auto &file : mesh.FieldFiles) files.insert(PackageOf(file));
    std::map<std::string, store::Hash128> result;
    for (const auto &file : files) {
        const auto asset = project::AssetReference(r, file);
        result.emplace(asset.string(), FileIdentity(r, file).value_or(store::Hash128{}));
    }
    return result;
}
void CacheLink::Refresh(const CacheSource &source, const usd::StageTime &time) {
    Times = source.Samples.Times;
    PointsOnly = source.Samples.PointsOnly;
    WidthsOnly = source.Samples.WidthsOnly;
    ClipsOnly = source.Samples.ClipsOnly;
    Origin = time.Start;
    Rate = time.TimeCodesPerSecond;
    if (auto *mesh = source.Mesh) Deformed = mesh->Skin != usd::NoIndex || mesh->BlendShapes != usd::NoIndex;
}
state::Entity CacheController(const state::Registry &r, state::Entity node) {
    if (const auto *link = r.try_get<const CacheLink>(node); link && r.valid(link->Controller) && r.all_of<CacheLink, GeometryCache>(link->Controller))
        return link->Controller;
    return node;
}
state::Entity SurfaceCache(const CookPlan &plan, uint32_t node) {
    while (node != NoNode && InputsOf(plan, node)) {
        node = NodeLinks(plan, node).front().FromNode;
        if (node != NoNode && plan.Nodes[node].Kind == KindOf<GeometryCache> && !plan.Nodes[node].InBuiltinSubgraph) return plan.Nodes[node].Entity;
    }
    return state::Null;
}
bool ApplyCacheRules(const state::Registry &r, const CookPlan &plan, uint32_t node, SubdivisionSurface &surface) {
    if (!surface.CacheRules) return false;
    const auto &rules = r.Resources.get<const CacheReaders>().Rules;
    const auto it = rules.find(SurfaceCache(plan, node));
    if (it == rules.end()) return false;
    surface.Boundary = it->second.Boundary;
    surface.Triangles = it->second.Triangles;
    surface.FaceVarying = it->second.FaceVarying;
    return true;
}

bool CacheReadsTime(const state::Registry &r, state::Entity node) {
    const auto owner = CacheController(r, node);
    const auto *p = r.try_get<const GeometryCache>(owner);
    return p && (p->UseSourceTime ? r.all_of<AnimationClips>(owner) : p->Speed != 0);
}
double CodeAt(const state::Registry &r, state::Entity node, const CacheLink &link, double frame) {
    const auto fps = r.get<const TimelineRange>(state::Document).Fps;
    const auto &p = r.get<const GeometryCache>(node);
    float seconds = p.SourceTime;
    if (const auto *clips = r.try_get<const AnimationClips>(node); p.UseSourceTime && clips)
        if (const auto *clip = animation::ActiveClip(r, *clips))
            for (const auto &channel : clip->Channels)
                if (channel.Target.Component == state::Key<GeometryCache>() && channel.Target.Offset == offsetof(GeometryCache, SourceTime))
                    animation::EvaluateChannel(channel, float((frame - 1) / fps), {&seconds, 1});
    const double code = link.Origin + (p.UseSourceTime ? double(seconds) * link.Rate : p.SourceOffset + (frame - p.StartFrame) * p.Speed * link.Rate / fps);
    const auto at = std::ranges::lower_bound(link.Times, code);
    const auto same = [&](double key) {
        if (p.UseSourceTime) return float((key - link.Origin) / link.Rate) == seconds;
        return std::abs(code - key) <= std::numeric_limits<double>::epsilon() * 4 * std::max(1., std::abs(key));
    };
    if (at != link.Times.end() && same(*at)) return *at;
    if (at != link.Times.begin() && same(at[-1])) return at[-1];
    return code;
}

std::expected<void, std::string> CheckCache(state::Registry &r, const CacheLink &link, usd::Time time) {
    const auto check = [&](const std::string &asset, store::Hash128 hash) -> std::expected<void, std::string> {
        const auto current = FileIdentity(r, project::ResolveAsset(r, asset));
        if (!current) return std::unexpected{std::format("Missing cache {}", asset)};
        if (*current != hash) return Changed(asset);
        return {};
    };
    // Check the full revision at open, reload and export. During playback only the
    // current clip and its neighbors contribute to interpolation across a switch.
    if (!time || link.ClipOwners.empty()) {
        // A read checks only its own volume files.
        for (const auto &[asset, hash] : link.Revision)
            if (auto status = time && IsVolumeFile(asset) ? std::expected<void, std::string>{} : check(asset, hash); !status) return status;
        return {};
    }
    const auto verify = [&](const std::string &file) -> std::expected<void, std::string> {
        auto it = link.Revision.find(PackageOf(file));
        if (it == link.Revision.end()) return {};
        return check(it->first, it->second);
    };
    if (auto status = verify(link.File); !status) return status;
    for (auto owner : link.ClipOwners) {
        const auto *binding = r.try_get<const usd::ValueClips>(owner);
        if (!binding) return std::unexpected{"Missing value clip owner"};
        for (const auto &set : binding->Sets) {
            if (auto status = verify(set.Manifest); !status) return status;
            const auto index = usd::ClipIndex(set.Active, *time);
            for (size_t i = index ? index - 1 : 0; i < std::min(index + 2, set.Active.size()); ++i)
                if (auto status = verify(set.Files[size_t(set.Active[i][1])]); !status) return status;
        }
    }
    return {};
}

std::expected<CacheReaders::Reader *, std::string> OpenReader(state::Registry &r, const CacheLink &link, CacheInterpolation mode, usd::Time time) {
    auto &cache = r.Resources.get<CacheReaders>();
    auto &readers = cache.Open;
    const auto matches = [&](const auto &item) { return item.ClipOwners == link.ClipOwners && item.Choices == link.Choices && (!link.ClipOwners.empty() || item.Revision == link.Revision); };
    auto it = std::ranges::find_if(readers, [&](const auto &item) { return item.Held && item.Asset == link.File && matches(item); });
    if (it == readers.end()) {
        const auto file = project::ResolveAsset(r, link.File);
        it = std::ranges::find_if(readers, [&](const auto &item) { return item.Path == file && matches(item); });
        if (auto status = CheckCache(r, link, it == readers.end() ? usd::Time{} : time); !status) return std::unexpected{status.error()};
        if (it == readers.end()) {
            std::erase_if(readers, [&](const auto &item) { return item.Path == file && item.ClipOwners.empty() && item.Revision != link.Revision; });
            if (readers.size() >= 8) readers.erase(readers.begin());
            auto stage = usd::OpenClips(r, file, link.Choices, link.ClipOwners);
            if (!stage) return std::unexpected{std::format("Cannot open {}", file.string())};
            readers.push_back({.Path = file.string(), .Choices = link.Choices, .Stage = std::move(*stage), .ClipOwners = link.ClipOwners});
            it = std::prev(readers.end());
            if (link.ClipOwners.empty()) it->Revision = link.Revision;
        }
        it->Asset = link.File;
    }
    const bool held = mode == CacheInterpolation::Held;
    if (!cache.Reading || it->Held != held) {
        usd::BeginSample(it->Stage, held);
        if (cache.Reading) it->Held = held;
    }
    return &*it;
}

std::expected<const usd::PointInstancer *, std::string> ReadInstances(state::Registry &r, state::Entity node, double frame, std::optional<double> baseFrame) {
    node = CacheController(r, node);
    const auto &link = r.get<const CacheLink>(node);
    const auto mode = r.get<const GeometryCache>(node).Interpolation;
    const auto t = CodeAt(r, node, link, frame);
    auto opened = OpenReader(r, link, mode, t);
    if (!opened) return std::unexpected{opened.error()};
    auto &reader = **opened;
    const auto base = baseFrame.transform([&](double f) { return CodeAt(r, node, link, f); });
    auto &cached = reader.Instances;
    if (cached && cached->Prim == link.Prim && cached->Time == t && cached->Base == base && cached->Mode == mode && cached->Edits == link.Edits) return &cached->Data;
    auto sample = usd::SampleInstances(reader.Stage, link.Prim, t, mode == CacheInterpolation::Source, base);
    if (!sample) return std::unexpected{sample.error()};
    if (!link.Edits.empty()) {
        std::map<int64_t, usd::PointInstancer::Placement *> rows;
        for (auto &row : sample->Placements) {
            auto [it, added] = rows.emplace(row.Id, &row);
            if (!added) it->second = nullptr;
        }
        for (const auto &edit : link.Edits) {
            using V = PlacementEdit::Visibility;
            if (edit.Visible != V::Original) {
                std::erase(sample->Invisible, edit.Id);
                std::erase(sample->Inactive, edit.Id);
            }
            auto *row = rows[edit.Id];
            if (!row) continue;
            auto &t = row->Pose;
            t.P += edit.Delta.P;
            t.R = t.R * edit.Delta.R;
            t.S *= edit.Delta.S;
            if (edit.Prototype >= 0 && size_t(edit.Prototype) < sample->Points.size()) row->Slot = edit.Prototype;
            if (edit.Visible == V::Hidden) sample->Invisible.push_back(edit.Id);
            if (edit.Visible == V::Deleted) row->Slot = -1;
        }
    }
    usd::PartitionInstances(*sample);
    return &cached.emplace(link.Prim, t, base, mode, link.Edits, std::move(*sample)).Data;
}

uint64_t CacheDomainHash(const MeshStore &store, uint32_t id, Element domain) {
    const Mesh mesh{store, id};
    uint64_t hash = store::Mix64(uint64_t(mesh.VertexCount()) + 1);
    if (const auto points = store.Points(id)) {
        hash = store::Mix64(hash ^ uint64_t(points->Basis) ^ (uint64_t(points->Wrap) << 32));
        for (const auto &s : points.Strands()) hash = store::Mix64(hash ^ s.Count);
        for (const auto v : points.Ids()) hash = store::Mix64(hash ^ std::bit_cast<uint64_t>(v));
        return hash;
    }
    if (domain != Element::Vertex) {
        const auto &connectivity = mesh.GetConnectivity();
        const auto corners = store.GetHandleValues(id, MeshStore::ElementDomain::Halfedge, store.Arenas().FaceCorners);
        for (auto f : mesh.faces()) {
            const auto range = connectivity.FaceRange(*f);
            hash = store::Mix64(hash ^ (range.y - range.x));
            for (uint32_t h = range.x; h < range.y; ++h) hash = store::Mix64(hash ^ corners[h]);
        }
    }
    return hash;
}
namespace {
// The field with its content and project file reference, or none for a missing file.
std::optional<VoxelGrid> Identified(state::Registry &r, VoxelGrid field) {
    const auto package = PackageOf(field.File);
    const auto member = field.File.substr(package.size());
    const auto identity = FileIdentity(r, project::ResolveAsset(r, package));
    if (!identity) return {};
    field.Content = HashOf(std::array{*identity, HashOf(std::span{member}), HashOf(std::span{field.Grid}), HashOf(field.Index)});
    field.File = project::AssetReference(r, package).string() + member;
    return field;
}
std::expected<std::shared_ptr<const VolumeStore::Source>, std::string> OpenVolume(const std::string &file) {
    auto mapping = usd::MapAsset(file);
    if (!mapping) return std::unexpected{mapping.error()};
    auto contents = vdb::Read(mapping->Bytes);
    if (!contents) return std::unexpected{contents.error()};
    return std::make_shared<const VolumeStore::Source>(std::move(*mapping), std::move(*contents));
}
// Open the file on a worker, allocate its grids on this thread and decode them on a worker.
// Return whether the read finished. The storage then has an error for each grid that isn't stored, without words for a file of no grids.
bool Advance(VolumeStore &store, VolumeStore::Read &read, bool wait) {
    const auto ready = [wait](const auto &future) {
        if (wait) future.wait();
        return future.wait_for(std::chrono::seconds{0}) == std::future_status::ready;
    };
    if (!read.Decoded.valid()) {
        if (!read.Opened.valid()) read.Opened = std::async(std::launch::async, OpenVolume, read.File);
        if (!ready(read.Opened)) return false;
        const auto source = read.Opened.get();
        if (!source) {
            read.Storage.assign(read.Grids.size(), std::unexpected{source.error()});
            return true;
        }
        const auto &contents = (*source)->Contents;
        for (const auto &grid : read.Grids) {
            if (const auto g = vdb::FindGrid(contents, grid.Grid, grid.Index)) {
                read.Storage.push_back(PlaceGrid(store, grid.Content, contents, *g));
                continue;
            }
            std::string reasons;
            for (const auto &reason : contents.Unread) reasons += " " + reason;
            read.Storage.push_back(std::unexpected{contents.Grids.empty() && reasons.empty() ? std::string{} : std::format("'{}' has no readable grid '{}'.{}", read.File, grid.Grid, reasons)});
        }
        read.Decoded = std::async(std::launch::async, [source = *source, storage = read.Storage] {
            return storage | std::views::transform([&](const auto &placed) { return placed && DecodeValues(*placed, source->Mapping.Bytes, source->Contents); }) | std::ranges::to<std::vector<bool>>();
        });
    }
    if (!ready(read.Decoded)) return false;
    const auto decoded = read.Decoded.get();
    for (size_t i = 0; i < decoded.size(); ++i) {
        auto &placed = read.Storage[i];
        if (!placed) continue;
        PublishGrid(store, std::move(*placed), decoded[i]);
        if (!decoded[i]) placed = std::unexpected{"has damaged values"};
    }
    return true;
}
// Queue a grid that the store doesn't hold with the others of its file.
void Queue(const state::Registry &r, VolumeStore &store, const VoxelGrid &grid) {
    const auto reads = [&](const auto &read) { return std::ranges::contains(read.Grids, grid.Content, &VoxelGrid::Content); };
    if (FindGrid(store, grid.Content) || std::ranges::any_of(store.Reads, reads)) return;
    const auto file = project::ResolveAsset(r, grid.File).string();
    const auto queued = std::ranges::find_if(store.Reads, [&](const auto &read) { return !read.Started() && read.File == file; });
    if (queued != store.Reads.end()) queued->Grids.push_back(grid);
    else store.Reads.push_back({.File = file, .Grids = {grid}});
}
} // namespace

std::expected<std::vector<VoxelGrid>, std::string> FieldsAt(state::Registry &r, state::Entity node, double frame) {
    const auto &link = r.get<const CacheLink>(node);
    const auto mode = r.get<const GeometryCache>(node).Interpolation;
    const auto time = CodeAt(r, node, link, frame);
    return OpenReader(r, link, mode, time).and_then([&](auto *reader) { return usd::SampleMesh(reader->Stage, link.Prim, time, mode == CacheInterpolation::Source); }).transform([](auto &&mesh) { return std::move(mesh.Fields); });
}

void ReadVolumesAhead(state::Registry &r) {
    constexpr uint64_t FramesAhead = 8;
    constexpr size_t ConcurrentReads = 2;
    auto &store = r.Resources.get<VolumeStore>();
    if (store.Contents.empty()) return;
    const auto &playback = r.get<const TimelinePlayback>(state::Document);
    const auto &range = r.get<const TimelineRange>(state::Document);
    const auto frame = int64_t(std::floor(playback.CurrentFrame));
    if (const auto period = int64_t(range.EndFrame) - range.StartFrame + 1; std::exchange(store.ReadFrame, frame) != frame && period > 1) {
        std::erase_if(store.Reads, [](const auto &read) { return !read.Started(); });
        for (const auto [mesh, reads, plan] : r.view<const TimeReads, const CookPlan>().each()) {
            const auto *record = TryRecordOf(r, mesh);
            if (!record || record->Grids.empty()) continue;
            // Upcoming frames take up to half of the budget, so that reading them doesn't release them.
            uint64_t bytes = 1;
            for (const auto &grid : record->Grids)
                if (const auto *stored = FindGrid(std::as_const(store), grid.Content)) bytes += uint64_t{stored->Values.Count} * sizeof(uint32_t);
            const auto ahead = int64_t(std::min(FramesAhead, store.Budget / 2 / bytes));
            for (const auto node : CacheNodes(reads, plan)) {
                if (!CacheReadsTime(r, node)) continue;
                for (int64_t k = 1; k <= ahead; ++k) {
                    const auto offset = (frame - range.StartFrame + (playback.Reverse ? -k : k)) % period;
                    const auto fields = FieldsAt(r, node, double(range.StartFrame + (offset + period) % period));
                    if (!fields) break;
                    for (const auto &field : *fields)
                        if (const auto grid = Identified(r, field)) Queue(r, store, *grid);
                }
            }
        }
    }
    for (size_t i = 0; i < std::min(store.Reads.size(), ConcurrentReads);) {
        if (Advance(store, store.Reads[i], false)) store.Reads.erase(store.Reads.begin() + long(i));
        else ++i;
    }
}

std::vector<VoxelGrid> ReadFields(state::Registry &r, std::span<const VoxelGrid> fields, std::vector<std::string> &problems) {
    auto &store = r.Resources.get<VolumeStore>();
    std::vector<VoxelGrid> grids;
    for (const auto &field : fields) {
        if (auto grid = Identified(r, field)) grids.push_back(std::move(*grid));
        else problems.push_back(std::format("{}: cannot read '{}'", field.Name, field.File));
    }
    for (const auto &grid : grids) Queue(r, store, grid);
    const auto wanted = [&](const auto &grid) { return std::ranges::contains(grids, grid.Content, &VoxelGrid::Content); };
    // Start every file before waiting for the first.
    for (const bool wait : {false, true}) {
        std::erase_if(store.Reads, [&](auto &read) {
            if (std::ranges::none_of(read.Grids, wanted) || !Advance(store, read, wait)) return false;
            for (const auto &[grid, placed] : std::views::zip(read.Grids, read.Storage))
                if (!placed && !placed.error().empty() && wanted(grid)) problems.push_back(std::format("{}: {}", grid.Name, placed.error()));
            return true;
        });
    }
    std::erase_if(grids, [&](const auto &grid) { return !FindGrid(store, grid.Content); });
    return grids;
}

std::expected<void, std::string> LoadVoxels(state::Registry &r, std::span<const VoxelGrid> grids) {
    if (std::ranges::all_of(grids, [&store = r.Resources.get<VolumeStore>()](const auto &grid) { return FindGrid(store, grid.Content); })) return {};
    std::vector<std::string> problems;
    const auto loaded = ReadFields(r, grids, problems);
    if (!problems.empty()) return std::unexpected{problems.front()};
    for (const auto &[grid, current] : std::views::zip(grids, loaded))
        if (grid.Content != current.Content) return Changed(grid.File);
    return {};
}

std::expected<void, std::string> StoreVoxels(state::Registry &r, std::span<VoxelGrid> grids) {
    if (std::ranges::all_of(grids, [](const auto &grid) { return grid.File.starts_with("asset:/"); })) return {};
    if (const auto held = LoadVoxels(r, grids); !held) return held;
    for (const auto &grid : grids)
        if (!HoldsTransform(r.Resources.get<const VolumeStore>(), grid)) return std::unexpected{std::format("The scale of grid '{}' is too small for a volume file", grid.Name)};
    const auto written = WriteVolume(r, {std::from_range, grids});
    if (!written) return std::unexpected{"Cannot write the volume's grids"};
    const auto stored = r.Resources.get<project::Assets>().Store("volume.vdb", *written);
    if (!stored) return std::unexpected{stored.error()};
    const auto fields = grids | std::views::transform([&](const auto &grid) { return VoxelGrid{.Name = grid.Name, .File = stored->string(), .Grid = grid.Name}; }) | std::ranges::to<std::vector>();
    std::vector<std::string> problems;
    auto held = ReadFields(r, fields, problems);
    if (!problems.empty()) return std::unexpected{problems.front()};
    std::ranges::move(held, grids.begin());
    return {};
}

std::expected<CacheSample, std::string> ReadCache(state::Registry &r, state::Entity node, double frame, std::optional<double> baseFrame, uint32_t live, std::span<Vertex> cage) {
    CacheSample sample;
    const auto &link = r.get<const CacheLink>(node);
    if (link.Slot != UINT32_MAX) {
        const auto data = ReadInstances(r, node, frame, baseFrame);
        if (!data) return std::unexpected{data.error()};
        if (link.Slot >= (*data)->Points.size()) return std::unexpected{"Missing prototype"};
        const auto &part = (*data)->Points[link.Slot];
        sample.Ids.reserve(part.Rows.size());
        for (auto row : part.Rows) sample.Ids.push_back((*data)->Placements[row].Id);
        sample.Source = usd::InstanceSource(**data, part);
        // A one-based ordinal survives point filtering. Zero denotes a new row.
        auto &rows = sample.Source.Attrs.Custom.emplace_back(AttributeNameOf(CacheRow), AttributeType::Int);
        rows.Words.resize(part.Rows.size());
        std::iota(rows.Words.begin(), rows.Words.end(), 1u);
        return sample;
    }
    const auto mode = r.get<const GeometryCache>(node).Interpolation;
    const auto time = CodeAt(r, node, link, frame);
    const auto reader = OpenReader(r, link, mode, time);
    if (!reader) return std::unexpected{reader.error()};
    const auto motion = mode == CacheInterpolation::Source;
    auto &store = r.Resources.get<MeshStore>();
    const auto &arena = store.Arenas().Vertices;
    const auto base = baseFrame.transform([&](double f) { return CodeAt(r, node, link, f); });
    if (!cage.empty() && usd::SamplePoints((*reader)->Stage, link.Prim, time, motion, cage, base)) {
        sample.Refreshed = SourceRefresh{.Moved = true, .PointsOnly = true};
        return sample;
    }
    if (live != InvalidOffset && store.Get(live).Grids.empty()) {
        const auto set = store.Get(live).Vertices;
        if (!set.Count || arena.LiveBound(set) != set.Count) live = InvalidOffset;
        else if (link.WidthsOnly && store.Get(live).PointData.Count) {
            const auto &data = store.Arenas().PointData;
            const auto range = store.Get(live).PointData;
            const auto field = store.Points(live)->Radius;
            const auto prim = usd::PrimAt((*reader)->Stage, link.Prim);
            const auto widths = prim ? usd::GetArray<float>(*prim, "widths", time) : std::nullopt;
            if (widths && field.Offset && widths->Elements.size() == field.Count) {
                const double factor = usd::MetersPerUnit((*reader)->Stage) * .5;
                if (std::ranges::any_of(widths->Elements, [&](float w) { return w < 0 || !std::isfinite(float(w * factor)); })) return std::unexpected{"Invalid widths"};
                auto words = data.Buffer.GetMutableSpan<uint32_t>({range.Offset + field.Offset, field.Count});
                std::ranges::transform(widths->Elements, words.begin(), [&](float w) { return std::bit_cast<uint32_t>(float(w * factor)); });
                sample.Refreshed = SourceRefresh{.BoundsOnly = true};
                return sample;
            }
        } else if (link.PointsOnly && usd::SamplePoints((*reader)->Stage, link.Prim, time, motion, arena.Buffer.GetMutableSpan<Vertex>(arena.Dense(set)), base)) {
            sample.Refreshed = SourceRefresh{.Moved = true, .PointsOnly = true};
            return sample;
        }
    }
    auto mesh = usd::SampleMesh((*reader)->Stage, link.Prim, time, motion, base);
    if (!mesh) return std::unexpected{mesh.error()};
    auto &source = sample.Source;
    source = usd::TakeMeshSource(*mesh);
    if (mesh->Kind == usd::MeshKind::Volume) {
        for (const auto &field : mesh->Fields) {
            const auto file = project::AssetReference(r, PackageOf(field.File)).string();
            const auto recorded = link.Revision.find(file);
            const auto current = FileIdentity(r, PackageOf(field.File));
            if (recorded != link.Revision.end() && current && *current != recorded->second) return Changed(file);
        }
        source.Grids = ReadFields(r, mesh->Fields, sample.Problems);
        if (source.Grids.empty() && !sample.Problems.empty()) return std::unexpected{sample.Problems.front()};
    }
    // Keep one slot per binding even if the current subset is empty.
    // Publishing the sample copies assignments from the live record.
    source.Primitives.MaterialIndices.resize(mesh->Slots.size());
    if (mesh->Subdivision) r.Resources.get<CacheReaders>().Rules[node] = mesh->Subdivision->Rules;
    if (live != InvalidOffset) sample.Refreshed = RefreshMeshSource(r, live, source);
    if (sample.Refreshed || !link.Deformed) return sample;
    auto &bindings = (*reader)->Bindings;
    if (!bindings.contains(link.Prim)) {
        const auto &stage = (*reader)->Stage;
        std::string_view root = link.Prim;
        while (!root.empty()) {
            const auto end = root.rfind('/');
            if (!end || end == root.npos) return std::unexpected{"Missing SkelRoot for geometry cache"};
            root = root.substr(0, end);
            const auto prim = usd::PrimAt(stage, root);
            if (prim && usd::IsSchema(*prim, "SkelRoot")) break;
        }
        auto scene = usd::ReadScene(stage, root);
        if (!scene) return std::unexpected{scene.error()};
        for (uint32_t i = 0; i < scene->Meshes.size(); ++i) {
            const auto &m = scene->Meshes[i];
            if (m.Skin == usd::NoIndex && m.BlendShapes == usd::NoIndex) continue;
            MeshSource source;
            usd::AttachDeform(*scene, i, source);
            bindings.emplace(m.Samples.Prim.empty() ? m.Path : m.Samples.Prim, CacheReaders::Reader::Binding{m.Data.Positions.size(), std::move(source.Deform), std::move(source.Morph)});
        }
    }
    const auto binding = bindings.find(link.Prim);
    if (binding == bindings.end() || binding->second.Count != source.Data.Positions.size())
        return std::unexpected{"Vertex count does not match the skin or blend shapes"};
    source.Deform = binding->second.Deform;
    source.Morph = binding->second.Morph;
    return sample;
}

std::expected<void, std::string> MakeCachesStatic(state::Registry &r, std::span<const state::Entity> group) {
    if (group.empty()) return {};
    CacheReadBatch batch{r.Resources.get<CacheReaders>()};
    const auto frame = r.get<const TimelinePlayback>(state::Document).CurrentFrame;
    std::vector<MeshSource> sources;
    for (auto e : group) {
        auto sample = ReadCache(r, e, frame);
        if (!sample) return std::unexpected{sample.error()};
        if (const auto stored = StoreVoxels(r, sample->Source.Grids); !stored) return stored;
        sources.push_back(std::move(sample->Source));
    }
    // Bake the sampled rules along with the control points before disconnecting the cache.
    if (!batch.Readers.Rules.empty()) {
        for (const auto [_, plan] : r.view<const CookPlan>().each()) {
            for (const auto &[i, n] : std::views::enumerate(plan.Nodes)) {
                if (n.Kind != KindOf<SubdivisionSurface> || n.InBuiltinSubgraph) continue;
                auto surface = r.get<const SubdivisionSurface>(n.Entity);
                if (!ApplyCacheRules(r, plan, uint32_t(i), surface)) continue;
                surface.CacheRules = false;
                r.replace<SubdivisionSurface>(n.Entity, surface);
            }
        }
    }
    const auto created = CreateMeshes(r, sources);
    ShadeNewMeshes(r);
    auto &store = r.Resources.get<MeshStore>();
    for (size_t i = 0; i < group.size(); ++i) {
        const auto e = group[i];
        const auto record = created[i].StoreId;
        ApplyCornerNormals(store, Mesh{store, record}, created[i].AuthoredCornerNormals, created[i].HeldCornerNormals);
        r.remove<GeometryCache, CacheLink, AnimationClips>(e);
        r.emplace<Source>(e);
        r.emplace<SourceState>(e, store::Hash128{}, record);
        r.patch<GraphNode>(e, [](auto &n) { n.Kind = KindOf<Source>; });
    }
    FinishSourceStates(r);
    for (const auto &mesh : created) store.Release(mesh.StoreId);
    return {};
}
} // namespace graph

namespace action::nodes {
void Apply(state::Registry &r, const EditCache &action) {
    using namespace graph;
    using Op = CacheChange::Operation;
    if (!action.Change || !r.all_of<GeometryCache>(action.Node)) return Fail(r, "Select a Geometry Cache node");
    const auto &edit = *action.Change;
    CacheReadBatch batch{r.Resources.get<CacheReaders>()};
    const auto node = CacheController(r, action.Node);
    const auto *old = r.try_get<const CacheLink>(node);
    if (!old && edit.Op != Op::Link) return Fail(r, "Link a file first");
    const auto frame = r.get<const TimelinePlayback>(state::Document).CurrentFrame;
    if (edit.Op == Op::Freeze) {
        const auto offset = CodeAt(r, node, *old, frame) - old->Origin;
        r.patch<GeometryCache>(node, [&](auto &value) {
            value.UseSourceTime = !r.all_of<AnimationClips>(node);
            if (value.UseSourceTime) value.SourceTime = float(offset / old->Rate);
            else {
                value.Speed = 0;
                value.SourceOffset = float(offset);
            }
        });
        return;
    }
    if (edit.Op == Op::EditPlacement || edit.Op == Op::ResetPlacement) {
        if (old->Slot == UINT32_MAX) return Fail(r, "Select a PointInstancer");
        if (edit.Op == Op::EditPlacement) {
            const auto rows = ReadInstances(r, node, frame);
            if (!rows) return Fail(r, rows.error());
            if (edit.Placement.Prototype < -1 || edit.Placement.Prototype >= int((*rows)->Points.size())) return Fail(r, "No such prototype");
            if (std::ranges::count((*rows)->Placements, edit.Placement.Id, &usd::PointInstancer::Placement::Id) > 1) return Fail(r, "This placement ID is not unique");
        }
        r.patch<CacheLink>(node, [&](auto &link) {
            std::erase_if(link.Edits, [&](const auto &e) { return e.Id == edit.Placement.Id; });
            if (edit.Op == Op::EditPlacement)
                link.Edits.push_back(edit.Placement);
        });
        return;
    }
    std::vector<state::Entity> group{node};
    for (const auto [other, link] : r.view<const CacheLink>().each())
        if (link.Controller == node || (edit.Op == Op::Reload && other != node && link.File == old->File)) group.push_back(other);
    if (edit.Op == Op::MakeStatic) {
        if (auto result = MakeCachesStatic(r, group); !result) Fail(r, result.error());
        return;
    }
    const auto path = project::ResolveAsset(r, edit.Op == Op::Reload ? old->File : edit.File);
    if (path.empty()) return Fail(r, "Choose a USD or OpenVDB file");
    std::erase_if(r.Resources.get<CacheReaders>().Open, [&](const auto &item) { return item.Path == path; });
    std::vector<CacheLink> links;
    std::optional<usd::Scene> scene;
    std::unordered_map<std::string_view, CacheSource> meshes, instancers;
    std::map<state::Entity, std::map<uint32_t, uint32_t>> slots;
    for (auto e : group) {
        CacheLink link;
        if (const auto *prior = r.try_get<const CacheLink>(e)) link = *prior;
        if (edit.Op == Op::Link) {
            const auto file = project::AssetReference(r, path).string();
            if (link.File != file) link.Choices.clear();
            link.ClipOwners.clear();
            link.File = file;
            link.Prim = edit.Prim;
        }
        if (!scene || links.back().Choices != link.Choices || links.back().ClipOwners != link.ClipOwners) {
            auto stage = usd::OpenClips(r, path, link.Choices, link.ClipOwners, true);
            if (!stage) return Fail(r, std::format("Cannot load {}", path.string()));
            auto loaded = usd::ReadScene(*stage);
            if (!loaded) return Fail(r, loaded.error());
            meshes.clear();
            instancers.clear();
            scene = std::move(*loaded);
            ForEachCacheSource(*scene, [&](size_t, const CacheSource &source) {
                auto &index = source.Mesh ? meshes : instancers;
                if (index.empty()) index.emplace("", source);
                index.try_emplace(source.Path, source);
                if (!source.Samples.Prim.empty()) index.try_emplace(source.Samples.Prim, source);
            });
            link.Revision = CacheRevision(r, *stage, *scene);
            if (auto status = CheckCache(r, link); !status) return Fail(r, status.error());
        } else link.Revision = links.back().Revision;
        const auto &index = link.Slot == UINT32_MAX ? meshes : instancers;
        const auto at = index.find(link.Prim);
        if (at == index.end()) return Fail(r, std::format("No compatible geometry at {} in {}", link.Prim, link.File));
        const auto &source = at->second;
        if (link.Prim.empty()) link.Prim = source.Samples.Prim.empty() ? source.Path : source.Samples.Prim;
        if (const auto *pi = source.Instancer) {
            const auto &prior = r.get<const CacheLink>(e);
            auto &target = link.PrototypePath;
            if (target.starts_with(prior.Prim + "/")) target.replace(0, prior.Prim.size(), link.Prim);
            const auto part = std::ranges::find(pi->Points, target, [&](const auto &item) { return scene->Prototypes[item.Prototype].Path; });
            if (part == pi->Points.end()) return Fail(r, std::format("No prototype {} on {}", target, link.Prim));
            link.Slot = part->Slot;
            slots[CacheController(r, e)][prior.Slot] = link.Slot;
        }
        link.Refresh(source, scene->Animation.Time);
        links.push_back(std::move(link));
    }
    // Prototype overrides address the same target after a relationship reorder.
    for (size_t i = 0; i < group.size(); ++i) {
        const auto it = slots.find(group[i]);
        if (it == slots.end()) continue;
        for (auto &placement : links[i].Edits) {
            if (placement.Prototype < 0) continue;
            const auto slot = it->second.find(uint32_t(placement.Prototype));
            if (slot == it->second.end()) return Fail(r, "Missing placement override target");
            placement.Prototype = int32_t(slot->second);
        }
    }
    for (size_t i = 0; i < group.size(); ++i) r.emplace_or_replace<CacheLink>(group[i], std::move(links[i]));
}
} // namespace action::nodes
