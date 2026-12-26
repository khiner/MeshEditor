#include "volume/VolumeStore.h"

#include "Parallel.h"
#include "SortUnique.h"
#include "TransformMath.h"
#include "metal/MetalCpp.h"

#include <atomic>
#include <deque>
#include <map>
#include <ranges>

namespace {
using vdb::BrickMask, vdb::BrickSide, vdb::Coord, vdb::ForEachCoord, vdb::Offset, vdb::Scale, vdb::Shift;
constexpr int32_t NodeSide = 1 << VolumeNodeLog2;
constexpr uint32_t MaxNodes = 1u << 26, BrickLogPerNode = VolumeNodeLog2 - VolumeBrickLog2;
constexpr int32_t NodeBricks = 1 << BrickLogPerNode; // Along each axis
constexpr uint32_t OriginWords = sizeof(Coord) / sizeof(uint32_t), TileWords = sizeof(vdb::Tile) / sizeof(uint32_t);
constexpr uint64_t BudgetDivisor = 8; // Of the memory that Metal recommends to stay within

// The entries of one lattice in the index buffer.
template<typename Word> struct Entries {
    vdb::Cells Nodes;
    std::span<Word> Words;
    uint32_t First;

    Word &Node(Coord node) const { return Words[CellIndex(Nodes, node)]; }
    // The entry of a brick, or its node's entry if the node has no bricks.
    Word &Brick(Coord brick) const {
        auto &node = Node(Shift(brick, BrickLogPerNode));
        if (node & VolumeTileBit) return node;
        return Words[node - First + vdb::BrickInNode(brick)];
    }
    uint32_t At(Coord brick) const { return Holds(Nodes, Shift(brick, BrickLogPerNode)) ? Brick(brick) : VolumeEmpty; }
};
Entries<const uint32_t> EntriesOf(const VolumeStore &store, uint32_t slot) {
    const auto &record = LatticeRecord(store, slot);
    return {NodesOf(record), store.Index.Get(store.Lattices[slot].Index), record.Nodes};
}

uint32_t FreeSlot(auto &slots, auto &&free) {
    const auto slot = uint32_t(std::ranges::find_if(slots, free) - slots.begin());
    if (slot == slots.size()) slots.emplace_back();
    return slot;
}

std::expected<uint32_t, std::string> AcquireLattice(VolumeStore &store, const vdb::Topology &topology) {
    const auto &[bricks, active, tiles] = topology;
    const auto hash = HashOf(std::array{HashOf(bricks), HashOf(active), HashOf(tiles)});
    if (const auto held = std::ranges::find_if(store.Lattices, [&](const auto &l) { return l.Grids && l.Topology == hash; }); held != store.Lattices.end()) {
        ++held->Grids;
        return uint32_t(held - store.Lattices.begin());
    }
    const auto bounds = vdb::BoundsOf(bricks, tiles);
    VolumeStore::Lattice lattice{.Topology = hash, .Active = active, .Min = bounds.first, .Max = bounds.second, .Grids = 1};
    for (const auto &mask : active)
        for (const auto word : mask) lattice.ActiveVoxels += std::popcount(word);
    for (const auto &tile : tiles)
        if (tile.Active) lattice.ActiveVoxels += uint64_t{tile.Side} * tile.Side * tile.Side;
    // Visit the first and last brick of each brick and tile.
    const auto each_cube = [&](auto &&fn) {
        const auto visit = [&](Coord origin, uint32_t side) {
            const auto lo = Shift(origin, VolumeBrickLog2);
            fn(lo, Offset(lo, int32_t(side >> VolumeBrickLog2) - 1));
        };
        for (const auto origin : bricks) visit(origin, BrickSide);
        for (const auto &tile : tiles) visit(tile.Origin, tile.Side);
    };
    // Border cells reach one brick below the minimum.
    const auto nodes = vdb::CellsBetween(Shift(Offset(lattice.Min, -int32_t(BrickSide)), VolumeNodeLog2), Shift(lattice.Max, VolumeNodeLog2), MaxNodes);
    if (!nodes) return std::unexpected{"spans too many voxels"};
    const auto node_count = CellCount(*nodes);
    VolumeLattice record{.FirstNode = nodes->First, .NodeCount = nodes->Count, .BrickCount = uint32_t(bricks.size()), .TileCount = uint32_t(tiles.size()), .BrickTiles = uint32_t(std::ranges::count(tiles, BrickSide, &vdb::Tile::Side))};

    // Allocate brick entries for each node that holds a brick, a brick-sized tile or a border.
    std::vector<uint32_t> node_entries(node_count, VolumeEmpty);
    uint32_t children = 0;
    const Entries planned{*nodes, std::span{node_entries}, 0};
    for (auto t = record.BrickTiles; t < record.TileCount; ++t) {
        const auto lo = Shift(tiles[t].Origin, VolumeNodeLog2);
        ForEachCoord(lo, Offset(lo, int32_t(tiles[t].Side) / NodeSide - 1), [&](Coord node) { planned.Node(node) = VolumeTileBit | t; });
    }
    each_cube([&](Coord lo, Coord hi) {
        ForEachCoord(Shift(Offset(lo, -1), BrickLogPerNode), Shift(hi, BrickLogPerNode), [&](Coord node) {
            if (auto &entry = planned.Node(node); entry == VolumeEmpty) entry = children++;
        });
    });

    const auto child_words = uint64_t{children} * VolumeNodeBricks, brick_words = uint64_t{bricks.size()} * OriginWords;
    const auto word_count = node_count + child_words + brick_words + uint64_t{tiles.size()} * TileWords;
    if (word_count >= VolumeTileBit) return std::unexpected{"spans too many voxels"};
    lattice.Index = store.Index.Allocate(uint32_t(word_count));
    record.Nodes = lattice.Index.Offset;
    const auto first_child = record.Nodes + uint32_t(node_count);
    record.Bricks = first_child + uint32_t(child_words);
    record.Tiles = record.Bricks + uint32_t(brick_words);
    const auto words = store.Index.GetMutable(lattice.Index);
    std::ranges::transform(node_entries, words.begin(), [&](uint32_t entry) { return entry & VolumeTileBit ? entry : first_child + entry * VolumeNodeBricks; });
    std::ranges::fill(words.subspan(node_count, child_words), VolumeEmpty);
    const auto write = [&](uint32_t offset, const auto &values) { std::ranges::copy(BytesOf(values), std::as_writable_bytes(words.subspan(offset - record.Nodes)).begin()); };
    write(record.Bricks, bricks);
    write(record.Tiles, tiles);
    const Entries entries{*nodes, words, record.Nodes};
    for (uint32_t b = 0; b < record.BrickCount; ++b) entries.Brick(Shift(bricks[b], VolumeBrickLog2)) = b;
    for (uint32_t t = 0; t < record.BrickTiles; ++t) entries.Brick(Shift(tiles[t].Origin, VolumeBrickLog2)) = VolumeTileBit | t;
    each_cube([&](Coord lo, Coord hi) {
        lo = Offset(lo, -1);
        for (int a = 0; a < 3; ++a) {
            auto far = hi;
            far[a] = lo[a];
            ForEachCoord(lo, far, [&](Coord brick) {
                if (auto &entry = entries.Brick(brick); entry == VolumeEmpty) entry = VolumeBorder;
            });
        }
    });

    const auto slot = FreeSlot(store.Lattices, [](const auto &l) { return !l.Grids; });
    store.Lattices[slot] = std::move(lattice);
    store.LatticeRecords.SetUsedSize(store.Lattices.size() * sizeof(VolumeLattice));
    store.LatticeRecords.GetMutableSpan<VolumeLattice>({slot, 1})[0] = record;
    return slot;
}

void ReleaseLattice(VolumeStore &store, uint32_t slot) {
    auto &lattice = store.Lattices[slot];
    if (--lattice.Grids) return;
    store.Index.Release(lattice.Index);
    lattice = {};
}

uint32_t FirstTileWord(uint32_t brick_count, const VolumeStore::Grid &grid) { return brick_count * vdb::BrickWords(grid.Type, grid.Half); }

float Magnitude(AttributeType type, const AttributeValue &value) {
    const auto v = Abs(ReadAs(type, value));
    return std::max({v.x, v.y, v.z});
}
template<typename T> float LargestMagnitude(const uint32_t *words, uint32_t count) {
    const auto *values = reinterpret_cast<const T *>(words);
    T lo{}, hi{};
    for (uint32_t i = 0; i < count; ++i) {
        lo = std::min(lo, values[i]);
        hi = std::max(hi, values[i]);
    }
    return std::max(-float(lo), float(hi));
}
float BrickMagnitude(const uint32_t *words, AttributeType type, bool half) {
    if (type == AttributeType::Bool) return std::ranges::any_of(std::span{words, vdb::BrickWords(type, half)}, std::identity{}) ? 1.f : 0.f;
    if (type == AttributeType::Int) return LargestMagnitude<int32_t>(words, vdb::BrickVoxels);
    const auto count = vdb::BrickVoxels * AttributeComponents(type);
    return half ? LargestMagnitude<_Float16>(words, count) : LargestMagnitude<float>(words, count);
}

void WriteTiles(const VolumeStore::Placed &placed, std::span<const AttributeValue> tiles) {
    auto out = placed.Values.begin() + FirstTileWord(placed.Record.BrickCount, placed.Held);
    for (const auto &tile : tiles) out = std::ranges::copy_n(tile.begin(), AttributeComponents(placed.Held.Type), out).out;
}
// Write and return the maxima. A filtered read reaches voxels up to one above, so each brick's maximum includes the seven bricks above it.
std::span<const float> WriteMaxima(const VolumeStore::Placed &placed, std::span<const AttributeValue> tiles) {
    const auto &grid = placed.Held;
    const auto count = placed.Record.BrickCount, words = vdb::BrickWords(grid.Type, grid.Half);
    const std::span maxima{reinterpret_cast<float *>(placed.Values.last(count).data()), count};
    std::vector<float> own(count);
    ParallelRuns(count, BricksPerRun, [&](uint32_t, size_t first, size_t last) {
        for (auto b = first; b < last; ++b) own[b] = BrickMagnitude(placed.Values.data() + b * words, grid.Type, grid.Half);
    });
    const Entries entries{NodesOf(placed.Record), placed.Index, placed.Record.Nodes};
    const auto *origins = reinterpret_cast<const Coord *>(placed.Index.data() + (placed.Record.Bricks - placed.Record.Nodes));
    ParallelRuns(count, BricksPerRun, [&](uint32_t, size_t first, size_t last) {
        for (auto b = first; b < last; ++b) {
            const auto brick = Shift(origins[b], VolumeBrickLog2);
            auto largest = 0.f;
            ForEachCoord(brick, Offset(brick, 1), [&](Coord at) {
                if (const auto entry = entries.At(at); entry < VolumeBorder) largest = std::max(largest, entry & VolumeTileBit ? Magnitude(grid.Type, tiles[entry & ~VolumeTileBit]) : own[entry]);
            });
            maxima[b] = largest;
        }
    });
    return maxima;
}
} // namespace

VolumeStore::VolumeStore(mtl::BufferContext &ctx) : Index{ctx}, Values{ctx}, LatticeRecords{ctx, 0}, GridRecords{ctx, 0}, Budget{ctx.Ctx.Device->recommendedMaxWorkingSetSize() / BudgetDivisor} {}

void Reset(VolumeStore &store, state::Registry &) {
    store.Reads.clear();
    store.Lattices.clear();
    store.Grids.clear();
    store.Contents.clear();
    store.Index.Reset();
    store.Values.Reset();
    store.LatticeRecords.SetUsedSize(0);
    store.GridRecords.SetUsedSize(0);
    store.Clock = 0;
    store.ReadFrame = 0;
}

vec3 ReadAs(AttributeType type, const AttributeValue &value) {
    if (type == AttributeType::Vec3) return std::bit_cast<vec3>(std::array{value[0], value[1], value[2]});
    return vec3{type == AttributeType::Int ? float(int32_t(value[0])) : type == AttributeType::Bool ? float(value[0] != 0u) :
                                                                                                      std::bit_cast<float>(value[0])};
}

AttributeValue WordsOf(AttributeType type, bool half, vec3 value) {
    if (type == AttributeType::Int || type == AttributeType::Bool) return {uint32_t(int32_t(value.x))};
    AttributeValue words{};
    for (uint32_t c = 0; c < AttributeComponents(type); ++c) words[c] = std::bit_cast<uint32_t>(half ? float(ToHalf(value[c])) : value[c]);
    return words;
}
VolumeBuffers BuffersOf(const VolumeStore &store) { return {store.Index.Buffer.Slot, store.Values.Buffer.Slot, store.LatticeRecords.Slot, store.GridRecords.Slot}; }
const VolumeLattice &LatticeRecord(const VolumeStore &store, uint32_t slot) { return store.LatticeRecords.GetSpan<VolumeLattice>({slot, 1})[0]; }

bool FitsBudget(const VolumeStore &store, const vdb::Topology &topology, uint32_t words) {
    const auto bricks = uint64_t{topology.Bricks.size()};
    return bricks * words * sizeof(uint32_t) <= store.Budget && (bricks + topology.Tiles.size()) * vdb::BrickVoxels <= UINT32_MAX;
}

const VolumeStore::Grid *FindGrid(const VolumeStore &store, store::Hash128 content) {
    const auto at = store.Contents.find(content);
    return at == store.Contents.end() ? nullptr : &store.Grids[at->second];
}
const VolumeStore::Grid *FindGrid(VolumeStore &store, store::Hash128 content) {
    const auto *grid = FindGrid(std::as_const(store), content);
    if (grid) store.Grids[grid - store.Grids.data()].Used = ++store.Clock;
    return grid;
}

std::expected<VolumeStore::Placed, std::string> PlaceGrid(VolumeStore &store, store::Hash128 content, vdb::GridHeader header, const vdb::Topology &topology) {
    const auto lattice = AcquireLattice(store, topology);
    if (!lattice) return std::unexpected{lattice.error()};
    const auto &record = LatticeRecord(store, *lattice);
    const auto words = uint64_t{record.BrickCount} * (vdb::BrickWords(header.Type, header.Half) + 1u) + uint64_t{topology.Tiles.size()} * AttributeComponents(header.Type);
    if (words > UINT32_MAX) {
        ReleaseLattice(store, *lattice);
        return std::unexpected{"holds too many voxels"};
    }
    const auto values = store.Values.Allocate(uint32_t(words));
    return VolumeStore::Placed{
        .Held = {std::move(header), content, *lattice, values},
        .Source = 0,
        .Record = record,
        .Index = store.Index.Get(store.Lattices[*lattice].Index),
        .Values = store.Values.GetMutable(values),
    };
}
std::expected<VolumeStore::Placed, std::string> PlaceGrid(VolumeStore &store, store::Hash128 content, const vdb::File &file, uint32_t index) {
    const auto &source = file.Grids[index];
    auto placed = PlaceGrid(store, content, source, file.Topologies[source.Topology]);
    if (placed) placed->Source = index;
    return placed;
}
bool DecodeValues(const VolumeStore::Placed &placed, std::span<const std::byte> bytes, const vdb::File &file) {
    const auto &tiles = file.Grids[placed.Source].Tiles;
    if (!vdb::ReadValues(bytes, file, placed.Source, placed.Values.first(FirstTileWord(placed.Record.BrickCount, placed.Held)))) return false;
    WriteTiles(placed, tiles);
    WriteMaxima(placed, tiles);
    return true;
}
void PublishGrid(VolumeStore &store, VolumeStore::Placed placed, bool decoded) {
    auto &grid = placed.Held;
    if (!decoded || store.Contents.contains(grid.Content)) {
        store.Values.Release(grid.Values);
        ReleaseLattice(store, grid.Lattice);
        return;
    }
    const auto first_tile = FirstTileWord(placed.Record.BrickCount, grid);
    const auto slot = FreeSlot(store.Grids, [](const auto &g) { return !g.Used; });
    store.GridRecords.SetUsedSize(store.Grids.size() * sizeof(VolumeGrid));
    store.GridRecords.GetMutableSpan<VolumeGrid>({slot, 1})[0] = {
        .Lattice = grid.Lattice,
        .Type = grid.Type,
        .Half = grid.Half,
        .Staggered = IsStaggered(grid),
        .Bricks = grid.Values.Offset,
        .Tiles = grid.Values.Offset + first_tile,
        .Maxima = grid.Values.Offset + grid.Values.Count - placed.Record.BrickCount,
        .Background = ReadAs(grid.Type, grid.Background),
    };
    grid.Used = ++store.Clock;
    store.Contents.emplace(grid.Content, slot);
    store.Grids[slot] = std::move(grid);
}

void PublishComputed(VolumeStore &store, VolumeStore::Placed placed) {
    if (placed.Held.Multiples.empty()) return PublishGrid(store, std::move(placed), false);
    const auto tiles = TileValues(store, placed.Held);
    const bool any = std::ranges::any_of(WriteMaxima(placed, tiles), [](float v) { return v != 0.f; }) || std::ranges::any_of(tiles, [&](const auto &v) { return Magnitude(placed.Held.Type, v) != 0.f; });
    PublishGrid(store, std::move(placed), any);
}

namespace {
// Replace the tiles that fill a node with one value by one tile.
void MergeTiles(std::vector<vdb::Tile> &tiles, std::vector<AttributeValue> &values) {
    if (tiles.size() < VolumeNodeBricks) return;
    std::map<Coord, std::vector<uint32_t>> nodes;
    for (uint32_t t = 0; t < tiles.size(); ++t)
        if (tiles[t].Side == BrickSide) nodes[Shift(tiles[t].Origin, VolumeNodeLog2)].push_back(t);
    for (const auto &[node, held] : nodes) {
        const auto first = held.front();
        if (held.size() != VolumeNodeBricks || std::ranges::any_of(held, [&](uint32_t t) { return tiles[t].Active != tiles[first].Active || values[t] != values[first]; })) continue;
        for (const auto t : held) tiles[t].Side = 0;
        tiles[first] = {Scale(node, NodeSide), uint32_t(NodeSide), tiles[first].Active};
    }
    const auto count = tiles.size() - std::ranges::remove_if(std::views::zip(tiles, values), [](const auto &tile) { return !std::get<0>(tile).Side; }).size();
    tiles.resize(count);
    values.resize(count);
}
} // namespace

std::optional<VoxelGrid> StoreBricks(VolumeStore &store, vdb::GridHeader grid, NewBricks bricks, const numeric::Matrix4 &transform) {
    constexpr size_t HashWords = 1u << 20;
    const auto words = vdb::BrickWords(grid.Type, grid.Half), components = AttributeComponents(grid.Type);
    const auto values_of = [&](size_t b) { return bricks.Values.subspan(b * words, words); };
    // Words repeat with this period in a brick with one value. Two voxels of halves share it.
    const auto constant = [&](size_t b) {
        const auto brick = values_of(b);
        const auto &active = bricks.Active[b];
        if (std::memcmp(brick.data(), brick.data() + components, (words - components) * sizeof(uint32_t)) || std::memcmp(active.data(), active.data() + 1, sizeof(active) - sizeof(active[0])) || (active[0] && ~active[0])) return false;
        if (grid.Type == AttributeType::Bool) return !brick[0] || !~brick[0];
        const auto *halves = reinterpret_cast<const _Float16 *>(brick.data());
        return !grid.Half || !std::memcmp(halves, halves + components, components * sizeof(_Float16));
    };
    const auto count = bricks.Origins.size();
    std::vector<uint8_t> tiled(count);
    ParallelRuns(count, BricksPerRun, [&](uint32_t, size_t first, size_t last) {
        for (auto b = first; b < last; ++b) tiled[b] = constant(b);
    });
    vdb::Topology topology{.Tiles = std::move(bricks.Tiles)};
    std::vector<uint32_t> kept;
    for (uint32_t b = 0; b < count; ++b) {
        if (!tiled[b]) {
            kept.push_back(b);
            topology.Bricks.push_back(bricks.Origins[b]);
            topology.Active.push_back(bricks.Active[b]);
            continue;
        }
        const auto value = BrickValue(grid, values_of(b), 0);
        const bool active = bricks.Active[b][0];
        if (!active && value == grid.Background) continue;
        topology.Tiles.push_back({bricks.Origins[b], BrickSide, active});
        bricks.TileValues.push_back(value);
    }
    MergeTiles(topology.Tiles, bricks.TileValues);
    vdb::SortTiles(topology.Tiles, bricks.TileValues);
    VoxelGrid out{.Name = grid.Name, .Transform = transform};
    auto placed = PlaceGrid(store, {}, std::move(grid), topology);
    if (!placed) return {};
    ParallelRuns(kept.size(), BricksPerRun, [&](uint32_t, size_t first, size_t last) {
        for (auto b = first; b < last; ++b) std::ranges::copy(values_of(kept[b]), placed->Values.begin() + b * words);
    });
    WriteTiles(*placed, bricks.TileValues);
    WriteMaxima(*placed, bricks.TileValues);

    auto &held = placed->Held;
    const auto value_words = placed->Values.size() - placed->Record.BrickCount;
    std::vector<store::Hash128> hashes((value_words + HashWords - 1) / HashWords);
    ParallelFor(uint32_t(hashes.size()), [&](uint32_t h) { hashes[h] = store::HashBytes(std::as_bytes(placed->Values.first(value_words).subspan(h * HashWords, std::min(HashWords, value_words - h * HashWords)))); });
    hashes.append_range(std::array{store.Lattices[held.Lattice].Topology, HashOf(std::array{uint32_t(held.Type), uint32_t(held.Half), uint32_t(held.Class), uint32_t(held.Vectors)}), HashOf(held.Background), HashOf(held.Transform)});
    held.Content = out.Content = HashOf(hashes);
    PublishGrid(store, std::move(*placed), true);
    FindGrid(store, out.Content);
    return out;
}

void AppendTiles(std::vector<vdb::Tile> &tiles, const vdb::Cells &bricks, std::span<const uint8_t> marked, bool active) {
    const auto &[first_brick, count] = bricks;
    const Coord last{first_brick[0] + int32_t(count.x) - 1, first_brick[1] + int32_t(count.y) - 1, first_brick[2] + int32_t(count.z) - 1};
    const auto first_node = Shift(first_brick, BrickLogPerNode), last_node = Shift(last, BrickLogPerNode);
    std::vector<std::vector<vdb::Tile>> layers(last_node[2] - first_node[2] + 1);
    ParallelFor(uint32_t(layers.size()), [&](uint32_t layer) {
        const auto z = first_node[2] + int32_t(layer);
        ForEachCoord({first_node[0], first_node[1], z}, {last_node[0], last_node[1], z}, [&](Coord node) {
            const auto corner = Scale(node, NodeBricks);
            const auto first = layers[layer].size();
            ForEachCoord(vdb::Max(corner, first_brick), vdb::Min(Offset(corner, NodeBricks - 1), last), [&](Coord b) {
                if (marked[CellIndex(bricks, b)]) layers[layer].push_back({Scale(b, BrickSide), BrickSide, active});
            });
            if (layers[layer].size() - first != VolumeNodeBricks) return;
            layers[layer].resize(first);
            layers[layer].push_back({Scale(node, NodeSide), uint32_t(NodeSide), active});
        });
    });
    for (const auto &layer : layers) tiles.append_range(layer);
}

std::vector<Coord> CrossingBricks(const VolumeStore &store, const VolumeStore::Grid &grid, const std::vector<bool> &tiles) {
    const auto entries = EntriesOf(store, grid.Lattice);
    // Every voxel of a cube with one side is on it.
    const auto side = [&](uint32_t entry) -> std::optional<bool> {
        if (entry >= VolumeBorder) return false;
        return entry & VolumeTileBit ? std::optional<bool>{tiles[entry & ~VolumeTileBit]} : std::nullopt;
    };
    const auto even = [&](std::optional<bool> own, Coord at, auto &&entry_at) {
        bool same = own.has_value();
        ForEachCoord(at, Offset(at, 1), [&](Coord c) { same = same && side(entry_at(c)) == own; });
        return same;
    };
    std::vector<std::vector<Coord>> nodes(CellCount(entries.Nodes));
    ParallelFor(uint32_t(nodes.size()), [&](uint32_t n) {
        const auto held = entries.Words[n];
        if (held == VolumeEmpty) return;
        const auto node = CellAt(entries.Nodes, n);
        const auto first = Scale(node, NodeBricks);
        // Only the last bricks of a tile reach past it, and nothing does if the nodes around them are on the same side.
        const bool tile = held & VolumeTileBit;
        const auto node_entry = [&](Coord c) { return Holds(entries.Nodes, c) ? entries.Node(c) : VolumeEmpty; };
        if (tile && even(side(held), node, [&](Coord c) { const auto entry = node_entry(c); return entry & VolumeTileBit ? entry : 0u; })) return;
        ForEachCoord(first, Offset(first, NodeBricks - 1), [&](Coord brick) {
            if (tile && brick[0] < first[0] + NodeBricks - 1 && brick[1] < first[1] + NodeBricks - 1 && brick[2] < first[2] + NodeBricks - 1) return;
            const auto entry = entries.Brick(brick);
            if (entry == VolumeEmpty || even(side(entry), brick, [&](Coord c) { return entries.At(c); })) return;
            nodes[n].push_back(Scale(brick, BrickSide));
        });
    });
    std::vector<Coord> bricks;
    for (const auto &node : nodes) bricks.append_range(node);
    return bricks;
}

std::vector<vec3> WriteCommonScalar(const VolumeStore::Placed &scalar, std::span<const VolumeStore::Placed> grids) {
    constexpr uint32_t RunVoxels = 1u << 15;
    constexpr float Relative = 0x1p-9f, Absolute = 0x1p-23f; // Twice the rounding of two halves
    const auto brick_count = scalar.Record.BrickCount, voxels = brick_count * vdb::BrickVoxels, runs = (voxels + RunVoxels - 1) / RunVoxels;
    // Visit runs of the bricks' voxels in parallel, and the tiles.
    const auto visit = [&](auto &&fn) {
        const auto values = [&]<typename T>(T, const VolumeStore::Placed &grid, uint32_t first_word) { return reinterpret_cast<T *>(grid.Values.data() + first_word); };
        ParallelFor(runs + 1, [&](uint32_t run) {
            const auto first = size_t{run} * RunVoxels;
            if (run < runs) fn(run, uint32_t(std::min<size_t>(RunVoxels, voxels - first)), [&](const auto &grid) { return values(_Float16{}, grid, 0) + first * AttributeComponents(grid.Held.Type); });
            else fn(run, scalar.Record.TileCount, [&](const auto &grid) { return values(float{}, grid, FirstTileWord(brick_count, grid.Held)); });
        });
    };
    // Components that are multiples of one scalar are also multiples of the component with the largest value.
    struct Largest {
        float Value{};
        size_t Grid{};
        uint32_t Component{};
        std::vector<vec3> Multiples{};
    };
    std::vector<Largest> of_runs(runs + 1);
    visit([&](uint32_t run, uint32_t count, auto &&values_of) {
        auto &largest = of_runs[run];
        uint32_t voxel = 0;
        for (size_t g = 0; g < grids.size(); ++g) {
            const auto *v = values_of(grids[g]);
            for (uint32_t k = 0; k < 3 * count; ++k)
                if (const auto value = std::abs(float(v[k])); value > largest.Value) largest = {value, g, k % 3}, voxel = k / 3;
        }
        if (largest.Value == 0.f) return;
        const auto value_at = [&](const auto &grid, uint32_t c) { return float(values_of(grid)[3 * voxel + c]); };
        const auto whole = value_at(grids[largest.Grid], largest.Component);
        for (const auto &grid : grids) largest.Multiples.push_back(vec3{value_at(grid, 0), value_at(grid, 1), value_at(grid, 2)} / whole);
    });
    const auto &[value, source, component, multiples] = *std::ranges::max_element(of_runs, {}, &Largest::Value);
    if (value == 0.f) return {};
    std::atomic<bool> fits{true};
    visit([&](uint32_t, uint32_t count, auto &&values_of) {
        if (!fits.load(std::memory_order_relaxed)) return;
        const auto *from = values_of(grids[source]);
        auto *out = values_of(scalar);
        for (uint32_t i = 0; i < count; ++i) out[i] = from[3 * i + component];
        bool close = true;
        for (size_t g = 0; g < grids.size(); ++g) {
            const auto *v = values_of(grids[g]);
            for (uint32_t i = 0; i < count; ++i)
                for (uint32_t c = 0; c < 3; ++c) {
                    const auto expected = multiples[g][c] * float(out[i]);
                    close &= std::abs(float(v[3 * i + c]) - expected) <= Relative * std::abs(expected) + Absolute;
                }
        }
        if (!close) fits.store(false, std::memory_order_relaxed);
    });
    return fits ? multiples : std::vector<vec3>{};
}

uint64_t UsedBytes(const VolumeStore &store) {
    uint64_t used = 0;
    for (const auto &grid : store.Grids) used += grid.Values.Count * sizeof(uint32_t);
    return used;
}
std::vector<uint32_t> GridsOverBudget(const VolumeStore &store, std::span<const store::Hash128> held) {
    std::vector<uint32_t> released;
    auto used = UsedBytes(store);
    std::vector<bool> kept(store.Grids.size());
    for (const auto &content : held)
        if (const auto at = store.Contents.find(content); at != store.Contents.end()) kept[at->second] = true;
    for (uint32_t g = 0; g < store.Grids.size(); ++g)
        if (store.Grids[g].Used && !kept[g]) released.push_back(g);
    std::ranges::sort(released, {}, [&](uint32_t g) { return store.Grids[g].Used; });
    uint32_t count = 0;
    while (count < released.size() && used > store.Budget) used -= store.Grids[released[count++]].Values.Count * sizeof(uint32_t);
    released.resize(count);
    return released;
}
void AliasGrid(VolumeStore &store, store::Hash128 content, store::Hash128 same) {
    if (const auto at = store.Contents.find(same); at != store.Contents.end()) store.Contents.emplace(content, uint32_t{at->second});
}
void ReleaseGrids(VolumeStore &store, std::span<const uint32_t> grids) {
    std::erase_if(store.Contents, [&](const auto &entry) { return std::ranges::contains(grids, entry.second); });
    for (const auto g : grids) {
        auto &grid = store.Grids[g];
        store.Values.Release(grid.Values);
        ReleaseLattice(store, grid.Lattice);
        grid = {};
    }
}

uint64_t LightCells(const VolumeStore &store, uint32_t slot, uint32_t log2) {
    const auto &record = LatticeRecord(store, slot);
    if (log2 > VolumeBrickLog2) return uint64_t{CellCount(NodesOf(record))} << 3 * (VolumeNodeLog2 - log2);
    return ((uint64_t{record.BrickCount} + record.BrickTiles) << 3 * (VolumeBrickLog2 - log2)) + uint64_t{record.TileCount - record.BrickTiles} * VolumeTileCells;
}

AABB BoundsOf(const std::pair<Coord, Coord> &voxels, const numeric::Matrix4 &transform) {
    const auto &[lo, hi] = voxels;
    return lo[0] > hi[0] ? AABB{} : TransformBox(ToAffine(transform), {ToVec3(lo) - .5f, ToVec3(hi) + .5f});
}
AABB BoundsOf(const VolumeStore &store, const VolumeStore::Grid &grid, const numeric::Matrix4 &placement) {
    const auto &lattice = store.Lattices[grid.Lattice];
    return BoundsOf({lattice.Min, lattice.Max}, numeric::Multiply(placement, grid.Transform));
}
void Include(AABB &box, const AABB &other) {
    box.Min = Min(box.Min, other.Min);
    box.Max = Max(box.Max, other.Max);
}
AABB TransformBox(const Affine &transform, const AABB &box) {
    const auto center = TransformPoint(transform, .5f * (box.Min + box.Max)), half = .5f * (box.Max - box.Min);
    const auto reach = Abs(transform.Linear[0]) * half.x + Abs(transform.Linear[1]) * half.y + Abs(transform.Linear[2]) * half.z;
    return {center - reach, center + reach};
}

vdb::VectorType VectorsOf(const VolumeStore &store, const VoxelGrid &grid) {
    using enum vdb::VectorType;
    const auto &stored = *FindGrid(store, grid.Content);
    if (stored.Type != AttributeType::Vec3) return Unset;
    if (IsStaggered(stored) || std::ranges::contains(VelocityNames, grid.Name)) return Contravariant;
    // USD has one role for normals of any length.
    return grid.Vectors == Unset || (grid.Vectors == Covariant && stored.Vectors == CovariantNormalized) ? stored.Vectors : grid.Vectors;
}
store::Hash128 GridKey(const VoxelGrid &grid) { return HashOf(std::array{grid.Content, HashOf(std::span{grid.Name}), HashOf(grid.Transform), HashOf(uint32_t(grid.Vectors))}); }
VectorTransform VectorTransformOf(const VolumeStore &store, const VoxelGrid &grid) {
    using enum vdb::VectorType;
    const auto matrix = ToAffine(grid.Transform);
    const auto type = VectorsOf(store, grid);
    if (type == Position && matrix != Affine{}) return {matrix, VectorChange::Transform};
    if (type == Unset || type == Invariant || matrix.Linear == mat3{1.f}) return {};
    if (type == Contravariant) return {{matrix.Linear, {}}, VectorChange::Transform};
    if (!Invertible(matrix)) return {};
    return {{Transpose(Inverse(matrix.Linear)), {}}, type == CovariantNormalized ? VectorChange::Normalize : VectorChange::Transform};
}
GridSource SourceOf(const VolumeStore &store, const VoxelGrid &grid) {
    const auto *stored = FindGrid(store, grid.Content);
    return {uint32_t(stored - store.Grids.data()), numeric::Multiply(grid.Transform, stored->Transform), VectorTransformOf(store, grid)};
}
VolumeRead ReadOf(const GridSource &source, const numeric::Matrix4 &object_from_point) {
    const bool same = source.Grid == InvalidOffset || source.ObjectFromVoxel == object_from_point;
    return {source.Grid, same ? Affine{} : ToAffine(numeric::Multiply(numeric::InverseAffine(source.ObjectFromVoxel), object_from_point)), source.Vectors};
}
bool KeepsAxes(const VectorTransform &t) {
    const auto &linear = t.Matrix.Linear;
    return t.Change == VectorChange::None || linear == mat3{vec3{linear[0].x, 0, 0}, vec3{0, linear[1].y, 0}, vec3{0, 0, linear[2].z}};
}
float LargestMagnitude(const VolumeStore &store, const VolumeStore::Grid &grid) {
    auto largest = Magnitude(grid.Type, grid.Background);
    for (const auto maximum : store.Values.Get(grid.Values).last(LatticeRecord(store, grid.Lattice).BrickCount)) largest = std::max(largest, std::bit_cast<float>(maximum));
    for (const auto &tile : TileValues(store, grid)) largest = std::max(largest, Magnitude(grid.Type, tile));
    return largest;
}

std::span<const Coord> BricksOf(const VolumeStore &store, uint32_t slot) {
    const auto &record = LatticeRecord(store, slot);
    return {reinterpret_cast<const Coord *>(store.Index.Get({record.Bricks, record.BrickCount * OriginWords}).data()), record.BrickCount};
}
std::span<const vdb::Tile> TilesOf(const VolumeStore &store, uint32_t slot) {
    const auto &record = LatticeRecord(store, slot);
    return {reinterpret_cast<const vdb::Tile *>(store.Index.Get({record.Tiles, record.TileCount * TileWords}).data()), record.TileCount};
}
vdb::Topology TopologyOf(const VolumeStore &store, uint32_t slot) { return {{std::from_range, BricksOf(store, slot)}, store.Lattices[slot].Active, {std::from_range, TilesOf(store, slot)}}; }
std::optional<uint32_t> TileAt(const VolumeStore &store, uint32_t slot, Coord voxel) {
    const auto entry = EntriesOf(store, slot).At(Shift(voxel, VolumeBrickLog2));
    return entry < VolumeBorder && entry & VolumeTileBit ? std::optional{entry & ~VolumeTileBit} : std::nullopt;
}
namespace {
BrickMask ActiveAt(const VolumeStore &store, uint32_t slot, Coord brick) {
    const auto entry = EntriesOf(store, slot).At(brick);
    if (entry >= VolumeBorder) return {};
    if (entry & VolumeTileBit) return TilesOf(store, slot)[entry & ~VolumeTileBit].Active ? vdb::FullBrick : BrickMask{};
    return store.Lattices[slot].Active[entry];
}
} // namespace

vdb::Topology UnionOf(const VolumeStore &store, const std::set<uint32_t> &lattices) {
    if (lattices.size() == 1) return TopologyOf(store, *lattices.begin());
    vdb::Topology out;
    constexpr std::array SideLog2{VolumeBrickLog2, VolumeNodeLog2, 12u};
    std::array<std::vector<Coord>, SideLog2.size()> tiles; // Their minimum voxels, by side
    for (const auto l : lattices) {
        out.Bricks.append_range(BricksOf(store, l));
        for (const auto &tile : TilesOf(store, l)) tiles[std::ranges::find(SideLog2, uint32_t(std::countr_zero(tile.Side))) - SideLog2.begin()].push_back(tile.Origin);
    }
    SortUnique(out.Bricks);
    for (auto k = SideLog2.size(); k--;) {
        const auto log2 = SideLog2[k];
        std::vector<Coord> smaller; // Cubes of this side that hold a brick or a smaller tile
        const auto mark = [&](const auto &origins) { smaller.append_range(origins | std::views::transform([&](Coord origin) { return Shift(origin, log2); })); };
        mark(out.Bricks);
        for (size_t s = 0; s < k; ++s) mark(tiles[s]);
        SortUnique(smaller);
        SortUnique(tiles[k]);
        for (const auto origin : tiles[k]) {
            if (!std::ranges::binary_search(smaller, Shift(origin, log2))) out.Tiles.push_back({origin, 1u << log2});
            else if (k) {
                const auto step = SideLog2[k - 1];
                const auto first = Shift(origin, step);
                ForEachCoord(first, Offset(first, (1 << (log2 - step)) - 1), [&](Coord c) { tiles[k - 1].push_back(Scale(c, 1 << step)); });
            }
        }
    }
    std::ranges::reverse(out.Tiles);
    out.Active.resize(out.Bricks.size());
    for (const auto l : lattices) {
        for (size_t b = 0; b < out.Bricks.size(); ++b) {
            const auto active = ActiveAt(store, l, Shift(out.Bricks[b], VolumeBrickLog2));
            for (size_t w = 0; w < active.size(); ++w) out.Active[b][w] |= active[w];
        }
        for (auto &tile : out.Tiles) tile.Active |= ActiveAt(store, l, Shift(tile.Origin, VolumeBrickLog2))[0] != 0;
    }
    return out;
}
std::optional<vdb::Topology> ReachedBricks(const VolumeStore &store, std::span<const GridRead> reads) {
    constexpr float Inset = 1e-3f; // A read with a weight this small doesn't count
    struct Reader {
        const VolumeStore::Grid &Grid;
        Affine GridFromVoxel, VoxelFromGrid;
        vec3 Reach;
        Entries<const uint32_t> Held;
        std::vector<AttributeValue> Tiles;
    };
    std::vector<Reader> readers;
    for (const auto &[slot, from, reach] : reads) {
        const auto &grid = store.Grids[slot];
        // The components of a staggered vector are read half a voxel away.
        readers.push_back({grid, from, Inverse(from), IsStaggered(grid) ? reach + .5f : reach, EntriesOf(store, grid.Lattice), TileValues(store, grid)});
    }
    const auto visit = [&](auto &&fn) {
        for (const auto &reader : readers) {
            const auto box = [&](Coord origin, uint32_t side) {
                const auto voxels = TransformBox(reader.VoxelFromGrid, {ToVec3(origin) - reader.Reach - (1.f - Inset), ToVec3(origin) + reader.Reach + (float(side) - Inset)});
                fn(Shift(CeilCoord(voxels.Min), VolumeBrickLog2), Shift(FloorCoord(voxels.Max), VolumeBrickLog2));
            };
            for (const auto origin : BricksOf(store, reader.Grid.Lattice)) box(origin, BrickSide);
            for (const auto &tile : TilesOf(store, reader.Grid.Lattice)) box(tile.Origin, tile.Side);
        }
    };
    Coord first{INT32_MAX, INT32_MAX, INT32_MAX}, last{INT32_MIN, INT32_MIN, INT32_MIN};
    visit([&](Coord lo, Coord hi) {
        first = vdb::Min(first, lo);
        last = vdb::Max(last, hi);
    });
    vdb::Topology out;
    if (first[0] > last[0]) return out;
    const auto cells = vdb::CellsBetween(first, last, MaxBrickCells);
    if (!cells) return {};
    std::vector<uint8_t> marked(CellCount(*cells));
    visit([&](Coord lo, Coord hi) {
        for (int32_t z = lo[2]; z <= hi[2]; ++z)
            for (int32_t y = lo[1]; y <= hi[1]; ++y) std::fill_n(&marked[CellIndex(*cells, {lo[0], y, z})], hi[0] - lo[0] + 1, uint8_t{1});
    });
    std::vector<vdb::Topology> layers(cells->Count.z);
    ParallelFor(cells->Count.z, [&](uint32_t layer) {
        const auto z = first[2] + int32_t(layer);
        ForEachCoord({first[0], first[1], z}, {last[0], last[1], z}, [&](Coord cell) {
            if (!marked[CellIndex(*cells, cell)]) return;
            const auto origin = Scale(cell, BrickSide);
            bool even = true, held = false;
            for (const auto &reader : readers) {
                const auto voxels = TransformBox(reader.GridFromVoxel, {ToVec3(origin), ToVec3(Offset(origin, 7))});
                const auto reach = reader.Reach - Inset;
                std::optional<AttributeValue> value;
                ForEachCoord(Shift(FloorCoord(voxels.Min - reach), VolumeBrickLog2), Shift(CeilCoord(voxels.Max + reach), VolumeBrickLog2), [&](Coord brick) {
                    if (!even) return;
                    const auto entry = reader.Held.At(brick);
                    const bool none = entry >= VolumeBorder;
                    const auto &own = none || !(entry & VolumeTileBit) ? reader.Grid.Background : reader.Tiles[entry & ~VolumeTileBit];
                    even = (none || entry & VolumeTileBit) && (!value || *value == own);
                    held |= !none;
                    value = own;
                });
                if (!even) break;
            }
            if (!even) layers[layer].Bricks.push_back(origin);
            else if (held) layers[layer].Tiles.push_back({origin, BrickSide, true});
        });
    });
    for (const auto &layer : layers) {
        out.Bricks.append_range(layer.Bricks);
        out.Tiles.append_range(layer.Tiles);
    }
    return out;
}
vdb::Topology BoxTopology(Coord min, Coord max) {
    vdb::Topology out;
    ForEachCoord(Shift(min, VolumeBrickLog2), Shift(max, VolumeBrickLog2), [&](Coord b) { out.Bricks.push_back(Scale(b, BrickSide)); });
    out.Active.assign(out.Bricks.size(), vdb::FullBrick);
    return out;
}
std::span<const uint32_t> BrickValues(const VolumeStore &store, const VolumeStore::Grid &grid) { return store.Values.Get({grid.Values.Offset, FirstTileWord(LatticeRecord(store, grid.Lattice).BrickCount, grid)}); }
std::vector<AttributeValue> TileValues(const VolumeStore &store, const VolumeStore::Grid &grid) {
    std::vector<AttributeValue> tiles(LatticeRecord(store, grid.Lattice).TileCount);
    const auto words = AttributeComponents(grid.Type);
    const auto values = store.Values.Get(grid.Values).subspan(FirstTileWord(LatticeRecord(store, grid.Lattice).BrickCount, grid));
    for (uint32_t t = 0; t < tiles.size(); ++t) std::ranges::copy_n(values.begin() + t * words, words, tiles[t].begin());
    return tiles;
}
AttributeValue BrickValue(const vdb::GridHeader &grid, std::span<const uint32_t> bricks, size_t voxel) {
    AttributeValue value{};
    if (grid.Type == AttributeType::Bool) return {bricks[voxel / 32] >> voxel % 32 & 1u};
    const auto components = AttributeComponents(grid.Type);
    for (uint32_t c = 0; c < components; ++c) {
        const auto at = components * voxel + c;
        value[c] = grid.Half ? std::bit_cast<uint32_t>(float(reinterpret_cast<const _Float16 *>(bricks.data())[at])) : bricks[at];
    }
    return value;
}

bool HoldsTransform(const VolumeStore &store, const VoxelGrid &grid) { return vdb::HoldsTransform(numeric::Multiply(grid.Transform, FindGrid(store, grid.Content)->Transform)); }
float MeanVoxelSize(const numeric::Matrix4 &object_from_voxel) { return std::cbrt(std::abs(Determinant(ToAffine(object_from_voxel).Linear))); }
std::optional<std::vector<std::byte>> WriteGrids(const VolumeStore &store, std::span<const VoxelGrid> grids) {
    std::vector<vdb::Topology> topologies;
    std::vector<uint32_t> lattices;
    std::vector<vdb::Grid> written;
    std::vector<std::span<const uint32_t>> values;
    std::deque<std::vector<uint32_t>> placed;
    for (const auto &grid : grids) {
        const auto &stored = *FindGrid(store, grid.Content);
        const auto topology = uint32_t(std::ranges::find(lattices, stored.Lattice) - lattices.begin());
        if (topology == lattices.size()) {
            lattices.push_back(stored.Lattice);
            topologies.push_back(TopologyOf(store, stored.Lattice));
        }
        auto &made = written.emplace_back(stored, topology, TileValues(store, stored));
        made.Name = grid.Name;
        made.Vectors = VectorsOf(store, grid);
        made.Transform = numeric::Multiply(grid.Transform, stored.Transform);
        values.push_back(BrickValues(store, stored));
        const auto to_object = VectorTransformOf(store, grid);
        // The distances of a level set scale with it.
        const auto scale = IsLevelSet(stored) && stored.Type == AttributeType::Float ? MeanVoxelSize(grid.Transform) : 1.f;
        if (to_object.Change == VectorChange::None && scale == 1.f) continue;
        const auto size = AttributeComponents(stored.Type);
        const auto place = [&](vec3 v) { return size == 3u ? TransformVector(to_object, v) : v * scale; };
        const auto place_value = [&](AttributeValue &value) { value = WordsOf(stored.Type, stored.Half, place(ReadAs(stored.Type, value))); };
        place_value(made.Background);
        std::ranges::for_each(made.Tiles, place_value);
        auto &words = placed.emplace_back(std::from_range, values.back());
        const auto place_all = [&]<typename T>(T *components, auto &&store_as) {
            ParallelRuns(words.size() * sizeof(uint32_t) / sizeof(T) / size, BricksPerRun * vdb::BrickVoxels, [&](uint32_t, size_t first, size_t last) {
                for (auto i = first; i < last; ++i) {
                    vec3 v{};
                    for (uint32_t c = 0; c < size; ++c) v[c] = float(components[size * i + c]);
                    v = place(v);
                    for (uint32_t c = 0; c < size; ++c) components[size * i + c] = store_as(v[c]);
                }
            });
        };
        if (stored.Half) place_all(reinterpret_cast<_Float16 *>(words.data()), ToHalf);
        else place_all(reinterpret_cast<float *>(words.data()), std::identity{});
        values.back() = words;
    }
    return vdb::Write(topologies, written, values);
}
