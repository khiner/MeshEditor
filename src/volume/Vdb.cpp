#include "volume/Vdb.h"

#include "Parallel.h"
#include "project/store/Hash.h"

#include <compression.h>

#include <atomic>
#include <map>
#include <ranges>
#include <set>

namespace vdb {
namespace {
constexpr int64_t Magic = 0x56444220;
// Version 222 moved compression settings into each grid. Version 300 is reserved for an incompatible layout.
constexpr uint32_t OldestVersion = 220, GridCompressionVersion = 222, WriteVersion = 224, UnsupportedVersion = 300;
constexpr uint32_t Zip = 1, ActiveMask = 2, Blosc = 4;
// Child counts per axis are 1 << 5 for upper nodes, 1 << 4 for lower nodes and 1 << 3 voxels for bricks.
constexpr uint32_t UpperLog = 5, LowerLog = 4;
constexpr uint32_t LowerSide = BrickSide << LowerLog, UpperSide = LowerSide << UpperLog;
constexpr int64_t MaxOrigin = 1 << 30; // Of the largest cubes of a file
constexpr std::string_view HalfSuffix{"_HalfFloat"}, TreeSuffix{"_5_4_3"};
constexpr size_t UuidSize = 36;
constexpr std::string_view Spaces{" \n\r\t\f\v"};
constexpr uint32_t BricksPerRun = 64; // Coded by one task

struct ValueKind {
    std::string_view Name;
    AttributeType Type;
    Scalar Value;
};
constexpr std::array ValueKinds{
    ValueKind{"float", AttributeType::Float, Scalar::Float},
    ValueKind{"vec3s", AttributeType::Vec3, Scalar::Float},
    ValueKind{"int32", AttributeType::Int, Scalar::Int32},
    ValueKind{"bool", AttributeType::Bool, Scalar::Bool},
    ValueKind{"half", AttributeType::Float, Scalar::Half},
    ValueKind{"double", AttributeType::Float, Scalar::Double},
    ValueKind{"int64", AttributeType::Int, Scalar::Int64},
    ValueKind{"mask", AttributeType::Bool, Scalar::Bool},
    ValueKind{"vec3i", AttributeType::Vec3, Scalar::Int32},
    ValueKind{"vec3d", AttributeType::Vec3, Scalar::Double},
};
constexpr std::array ClassNames{std::string_view{"unknown"}, std::string_view{"level set"}, std::string_view{"fog volume"}, std::string_view{"staggered"}};
constexpr std::array VectorTypeNames{std::string_view{}, std::string_view{"invariant"}, std::string_view{"covariant"}, std::string_view{"covariant normalize"}, std::string_view{"contravariant relative"}, std::string_view{"contravariant absolute"}};

constexpr uint32_t ScalarSize(Scalar s) {
    switch (s) {
        case Scalar::Bool: return 1;
        case Scalar::Half: return 2;
        case Scalar::Float:
        case Scalar::Int32: return 4;
        case Scalar::Double:
        case Scalar::Int64: return 8;
    }
    std::unreachable();
}
template<typename From, typename To> void ConvertFrom(const std::byte *from, To *to, size_t count) {
    for (size_t i = 0; i < count; ++i) {
        From value;
        std::memcpy(&value, from + i * sizeof(From), sizeof(From));
        to[i] = To(value);
    }
}
template<typename To> void Convert(const std::byte *from, Scalar scalar, To *to, size_t count) {
    switch (scalar) {
        case Scalar::Half: return ConvertFrom<_Float16>(from, to, count);
        case Scalar::Float: return ConvertFrom<float>(from, to, count);
        case Scalar::Double: return ConvertFrom<double>(from, to, count);
        case Scalar::Int32: return ConvertFrom<int32_t>(from, to, count);
        case Scalar::Int64: return ConvertFrom<int64_t>(from, to, count);
        case Scalar::Bool: return ConvertFrom<uint8_t>(from, to, count);
    }
}
// Convert the words of a numeric or boolean attribute value.
template<typename T> std::array<T, 3> ComponentsOf(const AttributeValue &words, AttributeType type) {
    const bool real = type == AttributeType::Float || type == AttributeType::Vec3;
    std::array<T, 3> components{};
    Convert(reinterpret_cast<const std::byte *>(words.data()), real ? Scalar::Float : Scalar::Int32, components.data(), AttributeComponents(type));
    return components;
}
// Call with a value of the scalar type that holds decoded components.
decltype(auto) WithComponent(AttributeType type, bool half, auto &&fn) {
    if (type == AttributeType::Bool) return fn(uint8_t{});
    if (type == AttributeType::Int) return fn(int32_t{});
    if (half) return fn(_Float16{});
    return fn(float{});
}

bool Bit(const uint64_t *mask, uint32_t i) { return (mask[i / 64] >> (i % 64)) & 1; }
uint32_t CountBits(std::span<const uint64_t> mask) {
    uint32_t count = 0;
    for (const auto word : mask) count += uint32_t(std::popcount(word));
    return count;
}
void ForEachBit(std::span<const uint64_t> mask, auto &&fn) {
    for (uint32_t w = 0; w < mask.size(); ++w)
        for (auto bits = mask[w]; bits; bits &= bits - 1) fn(w * 64 + uint32_t(std::countr_zero(bits)));
}

// Inclusive voxel bounds that any voxel extends.
constexpr std::pair<Coord, Coord> NoVoxels{{INT32_MAX, INT32_MAX, INT32_MAX}, {INT32_MIN, INT32_MIN, INT32_MIN}};
void Cover(std::pair<Coord, Coord> &bounds, Coord origin, uint32_t side) {
    bounds = {Min(bounds.first, origin), Max(bounds.second, Offset(origin, int32_t(side) - 1))};
}

struct Reader {
    std::span<const std::byte> Bytes;
    size_t At{};
    bool Failed{};

    const std::byte *Take(size_t size) {
        if (Failed || size > Bytes.size() - At) {
            Failed = true;
            return nullptr;
        }
        return Bytes.data() + std::exchange(At, At + size);
    }
    bool Copy(void *to, size_t size) {
        const auto *from = Take(size);
        if (from) std::memcpy(to, from, size);
        return from;
    }
    template<typename T> T Get() {
        T value{};
        Copy(&value, sizeof(T));
        return value;
    }
    std::string_view String() {
        const auto size = Get<uint32_t>();
        const auto *text = Take(size);
        return text ? std::string_view{reinterpret_cast<const char *>(text), size} : std::string_view{};
    }
    void Seek(int64_t at) {
        if (at < 0 || size_t(at) > Bytes.size()) Failed = true;
        else At = size_t(at);
    }
};

bool DecodeBuffer(std::span<const std::byte> from, std::byte *to, size_t size, compression_algorithm algorithm) {
    return compression_decode_buffer(reinterpret_cast<uint8_t *>(to), size, reinterpret_cast<const uint8_t *>(from.data()), from.size(), nullptr, algorithm) == size;
}

// Blosc splits a block into one stream per byte of its element type when each stream has at least 128 bytes.
constexpr uint32_t BloscHeaderSize = 16, BloscMaxSplits = 16, BloscMinSplitSize = 128;
constexpr uint8_t BloscShuffle = 1, BloscCopied = 2, BloscNoSplit = 16, BloscLz4 = 1 << 5;

bool DecodeBlosc(std::span<const std::byte> frame, std::byte *to, size_t size) {
    Reader in{frame};
    in.Take(2);
    const auto flags = in.Get<uint8_t>(), element = in.Get<uint8_t>();
    const auto total = in.Get<uint32_t>(), block_size = in.Get<uint32_t>();
    in.Take(4);
    if (in.Failed || total != size) return false;
    if (total == 0) return true;
    if (flags & BloscCopied) return in.Copy(to, size);
    if (flags >> 5 != BloscLz4 >> 5 || block_size == 0 || element == 0) return false;

    std::vector<std::byte> shuffled(flags & BloscShuffle && element > 1 ? std::min(block_size, total) : 0);
    for (uint32_t offset = 0, block = 0; offset < total; offset += block_size, ++block) {
        in.Seek(BloscHeaderSize + block * sizeof(uint32_t));
        in.Seek(in.Get<uint32_t>());
        const auto bytes = std::min(block_size, total - offset);
        const bool split = !(flags & BloscNoSplit) && element <= BloscMaxSplits && block_size / element >= BloscMinSplitSize && bytes == block_size;
        const auto streams = split ? element : 1u, stream_size = bytes / streams;
        auto *out = shuffled.empty() ? to + offset : shuffled.data();
        for (uint32_t s = 0; s < streams; ++s, out += stream_size) {
            const auto stored = in.Get<uint32_t>();
            const auto *stream = in.Take(stored);
            if (!stream) return false;
            if (stored == stream_size) std::memcpy(out, stream, stored);
            else if (!DecodeBuffer({stream, stored}, out, stream_size, COMPRESSION_LZ4_RAW)) return false;
        }
        if (shuffled.empty()) continue;
        const auto elements = bytes / element;
        for (uint32_t b = 0; b < element; ++b)
            for (uint32_t e = 0; e < elements; ++e) to[offset + e * element + b] = shuffled[b * elements + e];
        std::copy(shuffled.begin() + elements * element, shuffled.begin() + bytes, to + offset + elements * element);
    }
    return true;
}

// How a node stores its inactive values. Active mask compression drops them from the value array.
enum class Inactive : int8_t {
    Background,
    NegativeBackground,
    One,
    SelectBackground, // A mask selects the background over its negative
    SelectOne, // A mask selects the background over one stored value
    SelectTwo, // A mask selects the second of two stored values over the first
    All,
};
bool StoresOne(Inactive i) { return i == Inactive::One || i == Inactive::SelectOne || i == Inactive::SelectTwo; }
bool StoresSelection(Inactive i) { return i == Inactive::SelectBackground || i == Inactive::SelectOne || i == Inactive::SelectTwo; }

struct NodeValues {
    Inactive Kind{Inactive::All};
    const std::byte *First{}, *Second{}, *Selection{};
    uint32_t Count{}; // Stored values
    bool Compressed{};
    std::span<const std::byte> Data{};
};
// Locate the values of a node with `count` slots of which `active` are active.
NodeValues ReadNodeValues(Reader &in, const Encoding &encoding, uint32_t count, uint32_t active) {
    NodeValues values;
    if (!encoding.Legacy) values.Kind = Inactive{in.Get<int8_t>()};
    const auto value_size = encoding.Components * ScalarSize(encoding.Value);
    if (StoresOne(values.Kind)) values.First = in.Take(value_size);
    if (values.Kind == Inactive::SelectTwo) values.Second = in.Take(value_size);
    if (StoresSelection(values.Kind)) values.Selection = in.Take(count / 8);
    values.Count = encoding.Compression & ActiveMask && values.Kind != Inactive::All ? active : count;
    const auto size = size_t{values.Count} * encoding.Components * ScalarSize(encoding.Stored);
    // OpenVDB's half reader returns early when there are no values, before it reads their size.
    if (!(encoding.Compression & (Zip | Blosc)) || (size == 0 && encoding.Stored != encoding.Value)) {
        values.Data = {in.Take(size), size};
        return values;
    }
    const auto stored = in.Get<int64_t>();
    values.Compressed = stored > 0;
    const auto stored_size = size_t(std::abs(stored));
    if (!values.Compressed && stored_size != size) in.Failed = true;
    values.Data = {in.Take(stored_size), stored_size};
    return values;
}
template<typename T> T Negative(T value) { return std::same_as<T, uint8_t> ? T(!value) : T(-value); }
// Decode values into the components of `count` slots.
template<typename T> bool DecodeNodeValues(const NodeValues &values, const Encoding &encoding, std::span<const uint64_t> active, const T *background, uint32_t count, T *out) {
    const auto components = encoding.Components;
    const auto stored = size_t{values.Count} * components, size = stored * ScalarSize(encoding.Stored);
    std::array<std::byte, BrickVoxels * 3 * sizeof(double)> local;
    std::vector<std::byte> large(values.Compressed && size > local.size() ? size : 0);
    const auto *bytes = values.Data.data();
    if (values.Compressed) {
        auto *decoded = large.empty() ? local.data() : large.data();
        constexpr size_t ZlibHeaderSize = 2;
        if (encoding.Compression & Blosc ? !DecodeBlosc(values.Data, decoded, size) : values.Data.size() < ZlibHeaderSize || !DecodeBuffer(values.Data.subspan(ZlibHeaderSize), decoded, size, COMPRESSION_ZLIB)) return false;
        bytes = decoded;
    }
    if (values.Count == count) {
        Convert(bytes, encoding.Stored, out, stored);
        return true;
    }

    std::array<std::array<T, 3>, 2> inactive{};
    for (uint32_t c = 0; c < components; ++c) {
        inactive[1][c] = background[c];
        if (values.Kind == Inactive::Background) inactive[0][c] = background[c];
        else inactive[0][c] = Negative(background[c]);
    }
    if (values.First) Convert(values.First, encoding.Value, inactive[0].data(), components);
    if (values.Second) Convert(values.Second, encoding.Value, inactive[1].data(), components);
    for (uint32_t i = 0; i < count; ++i) {
        const bool second = values.Selection && (uint8_t(values.Selection[i / 8]) >> (i % 8)) & 1;
        std::copy_n(inactive[second].data(), components, out + size_t{i} * components);
    }
    const auto scalar_size = ScalarSize(encoding.Stored);
    ForEachBit(active, [&](uint32_t i) {
        Convert(bytes, encoding.Stored, out + size_t{i} * components, components);
        bytes += components * scalar_size;
    });
    return true;
}

// Locate the values of a brick. Boolean bricks store their origin and value bits uncompressed, and mask bricks store only their origin.
constexpr uint32_t OriginSize = sizeof(Coord);
NodeValues ReadBrick(Reader &in, const Encoding &encoding, const BrickMask &active) {
    in.Take(sizeof(BrickMask));
    if (encoding.Value == Scalar::Bool) {
        in.Take(OriginSize);
        return {.Data = encoding.MaskOnly ? std::as_bytes(std::span{active}) : std::span{in.Take(sizeof(BrickMask)), sizeof(BrickMask)}};
    }
    // Older bricks repeat their origin and store a buffer count.
    if (encoding.Legacy) in.Take(OriginSize + 1);
    return ReadNodeValues(in, encoding, BrickVoxels, CountBits(active));
}

Coord ChildOrigin(Coord node, uint32_t child, uint32_t log, uint32_t side) {
    const uint32_t mask = (1u << log) - 1;
    const std::array offset{child >> 2 * log, child >> log & mask, child & mask};
    for (uint32_t c = 0; c < 3; ++c) node[c] = int32_t(uint32_t(node[c]) + offset[c] * side);
    return node;
}

template<typename T> void AddTile(Topology &topology, Grid &grid, Coord origin, uint32_t side, bool active, const T *value) {
    AttributeValue words{};
    if constexpr (std::same_as<T, uint8_t>) words[0] = *value;
    else std::memcpy(words.data(), value, sizeof(T) * AttributeComponents(grid.Type));
    if (active || words != grid.Background) {
        topology.Tiles.emplace_back(origin, side, active);
        grid.Tiles.emplace_back(words);
    }
}

// Read an internal node's masks, tiles and children.
template<typename T> void ReadNode(Reader &in, const Encoding &encoding, Coord origin, uint32_t log, const T *background, Topology &topology, Grid &grid) {
    const uint32_t count = 1u << 3 * log, side = log == UpperLog ? LowerSide : BrickSide;
    std::vector<uint64_t> children(count / 64), active(count / 64);
    in.Copy(children.data(), count / 8);
    in.Copy(active.data(), count / 8);
    // Older nodes store one value per tile. Newer ones also store a value for each child.
    const auto stored = encoding.Legacy ? count - CountBits(children) : count;
    const auto values = ReadNodeValues(in, encoding, stored, CountBits(active));
    if (in.Failed) return;
    const auto read_children = [&] {
        ForEachBit(children, [&](uint32_t i) {
            const auto child = ChildOrigin(origin, i, log, side);
            if (log == UpperLog) return ReadNode(in, encoding, child, LowerLog, background, topology, grid);
            topology.Bricks.emplace_back(child);
            topology.Active.emplace_back(in.Get<BrickMask>());
        });
    };
    // Most nodes have no tiles other than the background.
    if (values.Kind == Inactive::Background && CountBits(active) == 0) return read_children();
    std::vector<T> decoded(size_t{stored} * encoding.Components);
    if (!DecodeNodeValues(values, encoding, active, background, stored, decoded.data())) {
        in.Failed = true;
        return;
    }
    for (uint32_t i = 0, next = 0; i < count; ++i) {
        if (Bit(children.data(), i)) continue;
        AddTile(topology, grid, ChildOrigin(origin, i, log, side), side, Bit(active.data(), i), &decoded[size_t{encoding.Legacy ? next++ : i} * encoding.Components]);
    }
    read_children();
}
void ReadTree(Reader &in, const Encoding &encoding, Topology &topology, Grid &grid) {
    WithComponent(grid.Type, false, [&]<typename T>(T) {
        const auto get_value = [&] {
            std::array<T, 3> value{};
            if (const auto *bytes = in.Take(encoding.Components * ScalarSize(encoding.Value))) Convert(bytes, encoding.Value, value.data(), encoding.Components);
            return value;
        };
        in.Take(sizeof(int32_t)); // Buffer count
        const auto background = get_value();
        if constexpr (std::same_as<T, uint8_t>) grid.Background[0] = background[0];
        else std::memcpy(grid.Background.data(), background.data(), sizeof(T) * encoding.Components);
        const auto tiles = in.Get<uint32_t>(), children = in.Get<uint32_t>();
        // Other code relies on cubes that don't overlap and coordinates that can be offset.
        std::set<Coord> origins;
        const auto get_origin = [&] {
            const auto origin = in.Get<Coord>();
            const bool placed = std::ranges::all_of(origin, [](int32_t c) { return c % int32_t(UpperSide) == 0 && std::abs(int64_t{c}) <= MaxOrigin; });
            in.Failed = in.Failed || !placed || !origins.insert(origin).second;
            return origin;
        };
        for (uint32_t i = 0; i < tiles && !in.Failed; ++i) {
            const auto origin = get_origin();
            const auto value = get_value();
            AddTile(topology, grid, origin, UpperSide, in.Get<uint8_t>(), value.data());
        }
        for (uint32_t i = 0; i < children && !in.Failed; ++i) ReadNode(in, encoding, get_origin(), UpperLog, background.data(), topology, grid);
    });
}

std::optional<numeric::Matrix4> ReadTransform(Reader &in) {
    using Vec = std::array<double, 3>;
    const auto name = in.String();
    auto m = numeric::Identity4;
    const auto scale = [&] {
        const auto value = in.Get<Vec>();
        for (uint32_t c = 0; c < 3; ++c) m[c * 5] = value[c];
        in.Take(4 * sizeof(Vec)); // Voxel size and inverse scales
    };
    const auto translate = [&] {
        const auto value = in.Get<Vec>();
        std::ranges::copy(value, m.begin() + 12);
    };
    if (name == "ScaleMap" || name == "UniformScaleMap") scale();
    else if (name == "TranslationMap") translate();
    else if (name == "ScaleTranslateMap" || name == "UniformScaleTranslateMap") {
        translate();
        scale();
    } else if (name == "AffineMap" || name == "UnitaryMap") m = in.Get<numeric::Matrix4>();
    else return {};
    return m;
}
void ReadMetadata(Reader &in, auto &&fn) {
    const auto count = in.Get<uint32_t>();
    for (uint32_t i = 0; i < count && !in.Failed; ++i) {
        const auto name = in.String();
        in.String(); // Type
        fn(name, in.String());
    }
}
} // namespace

std::expected<File, std::string> Read(std::span<const std::byte> bytes) {
    Reader in{bytes};
    if (in.Get<int64_t>() != Magic) return std::unexpected{"The file is not an OpenVDB file."};
    const auto version = in.Get<uint32_t>();
    if (version < OldestVersion || version >= UnsupportedVersion) return std::unexpected{std::format("OpenVDB file version {} is not supported.", version)};
    in.Take(2 * sizeof(uint32_t)); // Library version
    const bool has_offsets = in.Get<uint8_t>();
    const bool legacy = version < GridCompressionVersion;
    const auto file_compression = legacy && in.Get<uint8_t>() ? Zip : 0u;
    in.Take(UuidSize);
    ReadMetadata(in, [](auto, auto) {});

    // The parts of a file follow each other.
    const auto skip_to = [&](int64_t at) {
        if (at < int64_t(in.At)) in.Failed = true;
        else in.Seek(at);
    };

    File file;
    std::map<std::string_view, uint32_t> instance_sources;
    const auto count = in.Get<uint32_t>();
    for (uint32_t g = 0; g < count && !in.Failed; ++g) {
        const auto unique_name = in.String();
        const std::string name{unique_name.substr(0, unique_name.find('\x1e'))};
        auto type = in.String();
        const bool half = type.ends_with(HalfSuffix);
        if (half) type.remove_suffix(HalfSuffix.size());
        const auto parent = in.String();
        const auto begin = in.Get<int64_t>(), bricks = in.Get<int64_t>(), end = in.Get<int64_t>();
        const bool located = !in.Failed;
        const auto contents_at = in.At;
        if (has_offsets) skip_to(begin);

        const auto compression = legacy ? file_compression : in.Get<uint32_t>();
        GridClass grid_class{};
        VectorType vectors{};
        ReadMetadata(in, [&](auto key, auto value) {
            // OpenVDB ignores case and the spaces around these names.
            const auto from = value.find_first_not_of(Spaces);
            auto text = from == value.npos ? std::string{} : std::string{value.substr(from, value.find_last_not_of(Spaces) + 1 - from)};
            for (auto &c : text) c = c >= 'A' && c <= 'Z' ? char(c - 'A' + 'a') : c;
            const auto set = [&text](const auto &names, auto &to) {
                if (const auto it = std::ranges::find(names, text); it != names.end()) to = std::remove_cvref_t<decltype(to)>(it - names.begin());
            };
            if (key == "class") set(ClassNames, grid_class);
            else if (key == "vector_type") set(VectorTypeNames, vectors);
        });
        const auto transform = ReadTransform(in);
        const auto kind = std::ranges::find_if(ValueKinds, [&](const auto &k) { return type.starts_with("Tree_") && type.ends_with(TreeSuffix) && type.substr(5, type.size() - 5 - TreeSuffix.size()) == k.Name; });
        // Read the rest of the grid, or return why it is left out.
        const auto failure = [&] -> std::string {
            if (in.Failed) return "is damaged";
            if (!transform) return "has a transform that is not affine";
            if (kind == ValueKinds.end()) return std::format("has the unsupported type '{}'", type);
            if (!parent.empty()) {
                const auto source = instance_sources.find(parent);
                if (source == instance_sources.end()) return "shares the values of a missing grid";
                // Copy before appending to the same vectors.
                auto grid = file.Grids[source->second];
                grid.Name = name;
                grid.Class = grid_class;
                grid.Vectors = vectors;
                grid.Transform = *transform;
                file.Grids.emplace_back(std::move(grid));
                return {};
            }

            const bool real = kind->Value == Scalar::Float || kind->Value == Scalar::Double;
            Encoding encoding{
                .Value = kind->Value,
                .Stored = half && real ? Scalar::Half : kind->Value,
                .Components = AttributeComponents(kind->Type),
                .Compression = compression,
                .MaskOnly = kind->Name == "mask",
                .Legacy = legacy,
            };
            Grid grid{{.Name = name, .Type = kind->Type, .Half = encoding.Stored == Scalar::Half, .Class = grid_class, .Vectors = vectors, .Transform = *transform}};
            Topology topology;
            ReadTree(in, encoding, topology, grid);
            SortTiles(topology.Tiles, grid.Tiles);
            if (has_offsets && !in.Failed) skip_to(bricks);
            encoding.Bricks = in.At;
            grid.Encoding = encoding;
            if (has_offsets) {
                if (!in.Failed) skip_to(end);
            } else {
                for (const auto &active : topology.Active) ReadBrick(in, encoding, active);
            }
            if (in.Failed) return "is damaged";
            const auto shared = std::ranges::find(file.Topologies, topology);
            grid.Topology = uint32_t(shared - file.Topologies.begin());
            if (shared == file.Topologies.end()) file.Topologies.emplace_back(std::move(topology));
            instance_sources.emplace(unique_name, uint32_t(file.Grids.size()));
            file.Grids.emplace_back(std::move(grid));
            return {};
        }();
        if (failure.empty()) continue;
        file.Unread.emplace_back(std::format("Grid '{}' {}.", name, failure));
        // Offsets locate the grids that follow one with damaged contents. Without them the next grid starts after this one's unknown length.
        in.Failed = !has_offsets || !located || end < int64_t(contents_at);
        if (!in.Failed) in.Seek(end);
    }
    if (in.Failed && file.Unread.empty()) return std::unexpected{"The file is damaged."};
    return file;
}

bool ReadValues(std::span<const std::byte> bytes, const File &file, uint32_t g, std::span<uint32_t> out) {
    const auto &grid = file.Grids[g];
    const auto &encoding = grid.Encoding;
    const auto &active = file.Topologies[grid.Topology].Active;
    const auto count = uint32_t(active.size()), words = BrickWords(grid.Type, grid.Half);
    assert(out.size() == size_t{count} * words);
    // Each brick's size precedes its values, so locate every brick before decoding them in parallel.
    std::vector<NodeValues> values;
    values.reserve(count);
    Reader in{bytes, encoding.Bricks};
    for (const auto &mask : active) values.push_back(ReadBrick(in, encoding, mask));
    if (in.Failed) return false;

    std::atomic_bool ok{true};
    ParallelRuns(count, BricksPerRun, [&](uint32_t, size_t from, size_t last) {
        for (auto b = from; b < last; ++b) {
            auto *to = out.data() + b * words;
            if (encoding.Value == Scalar::Bool) std::memcpy(to, values[b].Data.data(), sizeof(BrickMask));
            else
                WithComponent(grid.Type, grid.Half, [&]<typename T>(T) {
                    const auto background = ComponentsOf<T>(grid.Background, grid.Type);
                    if (!DecodeNodeValues(values[b], encoding, active[b], background.data(), BrickVoxels, reinterpret_cast<T *>(to))) ok = false;
                });
        }
    });
    return ok;
}

namespace {
struct Writer {
    std::vector<std::byte> Bytes{};

    void Put(const void *from, size_t size) {
        const auto *bytes = static_cast<const std::byte *>(from);
        Bytes.insert(Bytes.end(), bytes, bytes + size);
    }
    void Put(const auto &value) { Put(&value, sizeof(value)); }
    void Put(std::string_view text) {
        Put(uint32_t(text.size()));
        Put(text.data(), text.size());
    }
};

// Append a Blosc frame, or the values themselves when compression does not shrink them.
void WriteBlosc(Writer &out, std::span<const std::byte> values, uint8_t element) {
    const auto size = uint32_t(values.size()), elements = size / element;
    const auto begin = out.Bytes.size();
    out.Put(int64_t{});
    if (size == 0) return;
    out.Put(std::array<uint8_t, 4>{2, 1, uint8_t(BloscLz4 | (element > 1 ? BloscShuffle : 0)), element}); // Blosc and LZ4 format versions, flags and element size
    out.Put(std::array{size, size, 0u, BloscHeaderSize + 4u}); // Total, block and frame sizes, and the block's offset
    std::vector<std::byte> shuffled(size);
    for (uint32_t b = 0; b < element; ++b)
        for (uint32_t e = 0; e < elements; ++e) shuffled[b * elements + e] = values[e * element + b];
    const auto streams = elements >= BloscMinSplitSize ? uint32_t{element} : 1u, stream_size = size / streams;
    for (uint32_t s = 0; s < streams; ++s) {
        const auto *stream = shuffled.data() + s * stream_size;
        const auto at = out.Bytes.size();
        out.Bytes.resize(at + sizeof(uint32_t) + stream_size);
        auto *to = out.Bytes.data() + at + sizeof(uint32_t);
        auto stored = uint32_t(compression_encode_buffer(reinterpret_cast<uint8_t *>(to), stream_size, reinterpret_cast<const uint8_t *>(stream), stream_size, nullptr, COMPRESSION_LZ4_RAW));
        if (stored == 0 || stored >= stream_size) {
            stored = stream_size;
            std::memcpy(to, stream, stream_size);
        }
        std::memcpy(out.Bytes.data() + at, &stored, sizeof(stored));
        out.Bytes.resize(at + sizeof(uint32_t) + stored);
    }
    const auto put_at = [&](size_t at, auto value) { std::memcpy(out.Bytes.data() + at, &value, sizeof(value)); };
    const auto frame = out.Bytes.size() - begin - sizeof(int64_t);
    if (frame < size) {
        put_at(begin, int64_t(frame));
        put_at(begin + sizeof(int64_t) + 12, uint32_t(frame));
    } else {
        out.Bytes.resize(begin + sizeof(int64_t));
        put_at(begin, -int64_t(size));
        out.Put(values.data(), size);
    }
}

// Write a node's values, leaving out inactive values that are the background or its negative.
template<typename T> void WriteNodeValues(Writer &out, std::span<const uint64_t> active, const uint64_t *children, const T *values, const T *background, uint32_t components) {
    const auto count = uint32_t(active.size() * 64);
    std::array<std::array<T, 3>, 2> outside{};
    for (uint32_t c = 0; c < components; ++c) outside[0][c] = background[c], outside[1][c] = Negative(background[c]);
    // Compare bits so that zeros keep their sign and equal NaNs match.
    const auto same = [&](uint32_t i, const auto &value) { return !std::memcmp(values + size_t{i} * components, value.data(), components * sizeof(T)); };
    auto kind = Inactive::Background;
    std::vector<uint64_t> selection(active.size()); // The background among the inactive values
    for (uint32_t i = 0; i < count && kind != Inactive::All; ++i) {
        if (Bit(active.data(), i) || (children && Bit(children, i))) continue;
        if (same(i, outside[0])) selection[i / 64] |= uint64_t{1} << (i % 64);
        else kind = same(i, outside[1]) ? Inactive::SelectBackground : Inactive::All;
    }
    out.Put(kind);
    if (kind == Inactive::All) return WriteBlosc(out, std::as_bytes(std::span{values, size_t{count} * components}), sizeof(T));
    if (kind == Inactive::SelectBackground) out.Put(selection.data(), count / 8);
    std::vector<T> stored;
    stored.reserve(size_t{CountBits(active)} * components);
    ForEachBit(active, [&](uint32_t i) { stored.insert(stored.end(), values + size_t{i} * components, values + size_t{i + 1} * components); });
    if (stored.empty() && std::same_as<T, _Float16>) return;
    WriteBlosc(out, std::as_bytes(std::span{std::as_const(stored)}), sizeof(T));
}

// A brick with side 1, or a tile smaller than an upper node, and its number in the topology.
struct Cube {
    Coord Origin;
    uint32_t Side, Number;
};
Coord Corner(Coord at, uint32_t side) {
    for (auto &c : at) c &= ~int32_t(side - 1);
    return at;
}
uint32_t ChildIndex(Coord at, uint32_t log, uint32_t side) {
    const auto index = [&](uint32_t c) { return uint32_t(at[c]) / side & ((1u << log) - 1); };
    return index(0) << 2 * log | index(1) << log | index(2);
}

// Write an internal node's masks and tile values, and then its children. List the bricks in the order of the file.
template<typename T> void WriteNode(Writer &out, const Topology &topology, const Grid &grid, uint32_t log, std::span<const Cube> cubes, std::vector<uint32_t> &bricks) {
    const auto components = AttributeComponents(grid.Type);
    const uint32_t count = 1u << 3 * log, side = log == UpperLog ? LowerSide : BrickSide;
    std::vector<uint64_t> child_mask(count / 64), active(count / 64);
    std::vector<T> values(size_t{count} * components);
    const auto background = ComponentsOf<T>(grid.Background, grid.Type);
    for (uint32_t i = 0; i < count; ++i) std::copy_n(background.data(), components, values.data() + size_t{i} * components);
    for (const auto &cube : cubes) {
        const auto i = ChildIndex(cube.Origin, log, side);
        const auto bit = uint64_t{1} << (i % 64);
        if (cube.Side != side) {
            child_mask[i / 64] |= bit;
            continue;
        }
        if (topology.Tiles[cube.Number].Active) active[i / 64] |= bit;
        std::copy_n(ComponentsOf<T>(grid.Tiles[cube.Number], grid.Type).data(), components, values.data() + size_t{i} * components);
    }
    out.Put(child_mask.data(), count / 8);
    out.Put(active.data(), count / 8);
    WriteNodeValues<T>(out, active, child_mask.data(), values.data(), background.data(), components);
    for (const auto &child : cubes | std::views::chunk_by([&](const Cube &a, const Cube &b) { return ChildIndex(a.Origin, log, side) == ChildIndex(b.Origin, log, side); })) {
        const auto &first = child.front();
        if (first.Side == side) continue;
        if (log == UpperLog) {
            WriteNode<T>(out, topology, grid, LowerLog, child, bricks);
        } else {
            out.Put(topology.Active[first.Number]);
            bricks.push_back(first.Number);
        }
    }
}

bool OnlyScales(const numeric::Matrix4 &m) { return m[1] == 0 && m[2] == 0 && m[4] == 0 && m[6] == 0 && m[8] == 0 && m[9] == 0 && m[0] != 0 && m[5] != 0 && m[10] != 0; }
void WriteTransform(Writer &out, const numeric::Matrix4 &m) {
    using Vec = std::array<double, 3>;
    const Vec scale{m[0], m[5], m[10]};
    if (!OnlyScales(m)) {
        out.Put(std::string_view{"AffineMap"});
        out.Put(m);
        return;
    }
    const auto each = [&](auto &&fn) { return Vec{fn(scale[0]), fn(scale[1]), fn(scale[2])}; };
    // OpenVDB's level set tools require a uniform scale map.
    out.Put(scale[0] == scale[1] && scale[1] == scale[2] ? std::string_view{"UniformScaleTranslateMap"} : std::string_view{"ScaleTranslateMap"});
    out.Put(Vec{m[12], m[13], m[14]});
    out.Put(scale);
    out.Put(each([](double s) { return std::abs(s); }));
    out.Put(each([](double s) { return 1 / s; }));
    out.Put(each([](double s) { return 1 / (s * s); }));
    out.Put(each([](double s) { return 0.5 / s; }));
}
void WriteMetadata(Writer &out, const Topology &topology, const Grid &grid) {
    const auto put = [&](std::string_view name, std::string_view type, const auto &value) {
        out.Put(name);
        out.Put(type);
        out.Put(uint32_t(sizeof(value)));
        out.Put(value);
    };
    auto bounds = NoVoxels;
    int64_t voxels = 0;
    for (uint32_t b = 0; b < topology.Bricks.size(); ++b) {
        voxels += CountBits(topology.Active[b]);
        auto whole = bounds;
        Cover(whole, topology.Bricks[b], BrickSide);
        if (whole != bounds) ForEachBit(topology.Active[b], [&](uint32_t i) { Cover(bounds, ChildOrigin(topology.Bricks[b], i, 3, 1), 1); });
    }
    for (const auto &tile : topology.Tiles) {
        if (!tile.Active) continue;
        voxels += int64_t{tile.Side} * tile.Side * tile.Side;
        Cover(bounds, tile.Origin, tile.Side);
    }
    const bool any = voxels > 0;
    const auto put_text = [&](std::string_view name, std::string_view value) {
        out.Put(name);
        out.Put(std::string_view{"string"});
        out.Put(value);
    };
    out.Put((any ? 6u : 4u) + (grid.Vectors != VectorType::Unset));
    put_text("class", ClassNames[size_t(grid.Class)]);
    if (any) {
        put("file_bbox_max", "vec3i", bounds.second);
        put("file_bbox_min", "vec3i", bounds.first);
    }
    put("file_voxel_count", "int64", voxels);
    put("is_saved_as_half_float", "bool", grid.Half);
    put_text("name", grid.Name);
    if (grid.Vectors != VectorType::Unset) put_text("vector_type", VectorTypeNames[size_t(grid.Vectors)]);
}
} // namespace

std::optional<uint32_t> FindGrid(const File &file, std::string_view name, uint32_t index) {
    for (uint32_t g = 0; g < file.Grids.size(); ++g)
        if ((name.empty() || file.Grids[g].Name == name) && !index--) return g;
    return {};
}

std::pair<Coord, Coord> BoundsOf(std::span<const Coord> bricks, std::span<const Tile> tiles) {
    if (bricks.empty() && tiles.empty()) return {{0, 0, 0}, {-1, -1, -1}};
    auto bounds = NoVoxels;
    for (const auto &brick : bricks) Cover(bounds, brick, BrickSide);
    for (const auto &tile : tiles) Cover(bounds, tile.Origin, tile.Side);
    return bounds;
}
void SortTiles(std::vector<Tile> &tiles, std::vector<AttributeValue> &values) {
    std::ranges::stable_partition(std::views::zip(tiles, values), [](const auto &tile) { return std::get<0>(tile).Side == BrickSide; });
}

namespace {
// A UUID from a hash of the contents. Equal grids write equal bytes.
std::string ContentIdentifier(std::span<const Topology> topologies, std::span<const Grid> grids, std::span<const std::span<const uint32_t>> values) {
    std::vector<store::Hash128> parts;
    const auto add = [&](auto &&items) { parts.emplace_back(store::HashBytes(std::as_bytes(std::span{items}))); };
    for (const auto &topology : topologies) {
        add(topology.Bricks), add(topology.Active), add(topology.Tiles);
    }
    for (uint32_t g = 0; g < grids.size(); ++g) {
        const auto &grid = grids[g];
        add(grid.Name), add(grid.Transform), add(grid.Background), add(grid.Tiles), add(values[g]);
        add(std::array{uint32_t(grid.Type), uint32_t(grid.Half), uint32_t(grid.Class), uint32_t(grid.Vectors), grid.Topology});
    }
    const auto hex = store::Hex(store::HashBytes(std::as_bytes(std::span{parts})));
    return std::format("{}-{}-4{}-8{}-{}", hex.substr(0, 8), hex.substr(8, 4), hex.substr(13, 3), hex.substr(17, 3), hex.substr(20, 12));
}
} // namespace

bool HoldsTransform(const numeric::Matrix4 &m) {
    const auto determinant = m[0] * (m[5] * m[10] - m[6] * m[9]) - m[1] * (m[4] * m[10] - m[6] * m[8]) + m[2] * (m[4] * m[9] - m[5] * m[8]);
    return OnlyScales(m) || std::abs(determinant) >= 3e-15;
}
std::optional<std::vector<std::byte>> Write(std::span<const Topology> topologies, std::span<const Grid> grids, std::span<const std::span<const uint32_t>> values) {
    if (!std::ranges::all_of(grids, HoldsTransform, &Grid::Transform)) return {};
    Writer file;
    file.Put(Magic);
    file.Put(std::array{WriteVersion, 11u, 0u}); // File version, then the first library version that wrote it
    file.Put(uint8_t{1}); // Grids store their offsets
    file.Put(ContentIdentifier(topologies, grids, values).data(), UuidSize);
    file.Put(uint32_t{}); // File metadata entries
    file.Put(uint32_t(grids.size()));

    std::map<std::string_view, uint32_t> name_counts;
    for (const auto &grid : grids) ++name_counts[grid.Name];
    std::map<std::string_view, uint32_t> name_uses;
    for (uint32_t g = 0; g < grids.size(); ++g) {
        const auto &grid = grids[g];
        const auto &topology = topologies[grid.Topology];
        std::vector<uint32_t> root_tiles;
        std::vector<Cube> cubes;
        for (uint32_t b = 0; b < topology.Bricks.size(); ++b) cubes.emplace_back(topology.Bricks[b], 1u, b);
        for (uint32_t t = 0; const auto &tile : topology.Tiles) {
            if (tile.Side == UpperSide) root_tiles.push_back(t++);
            else cubes.emplace_back(tile.Origin, tile.Side, t++);
        }
        std::ranges::sort(cubes, {}, [](const Cube &cube) { return std::tuple{Corner(cube.Origin, UpperSide), Corner(cube.Origin, LowerSide), cube.Origin}; });
        auto uppers = cubes | std::views::chunk_by([](const Cube &a, const Cube &b) { return Corner(a.Origin, UpperSide) == Corner(b.Origin, UpperSide); });
        // OpenVDB requires unique names. It ignores the text after the separator.
        const bool suffix = grid.Name.empty() || name_counts[grid.Name] > 1;
        const auto unique_name = suffix ? std::format("{}\x1e{}", grid.Name, name_uses[grid.Name]++) : grid.Name;
        const auto kind = std::ranges::find(ValueKinds, grid.Type, &ValueKind::Type);

        Writer body;
        body.Put(Blosc | ActiveMask);
        WriteMetadata(body, topology, grid);
        WriteTransform(body, grid.Transform);
        body.Put(int32_t{1}); // Buffer count
        std::vector<uint32_t> bricks;
        bricks.reserve(topology.Bricks.size());
        WithComponent(grid.Type, grid.Half, [&]<typename T>(T) {
            // Background and root tile values keep the grid's full type. A boolean is the first byte of its word.
            const auto size = grid.Type == AttributeType::Bool ? 1 : sizeof(uint32_t) * AttributeComponents(grid.Type);
            body.Put(grid.Background.data(), size);
            body.Put(std::array{uint32_t(root_tiles.size()), uint32_t(std::ranges::distance(uppers))});
            for (const auto t : root_tiles) {
                body.Put(topology.Tiles[t].Origin);
                body.Put(grid.Tiles[t].data(), size);
                body.Put(uint8_t(topology.Tiles[t].Active));
            }
            for (const auto &upper : uppers) {
                body.Put(Corner(upper.front().Origin, UpperSide));
                WriteNode<T>(body, topology, grid, UpperLog, upper, bricks);
            }
        });
        std::vector<Writer> runs((bricks.size() + BricksPerRun - 1) / BricksPerRun);
        const auto words = BrickWords(grid.Type, grid.Half);
        ParallelRuns(bricks.size(), BricksPerRun, [&](uint32_t run, size_t from, size_t last) {
            for (auto i = from; i < last; ++i) {
                const auto b = bricks[i];
                const auto *brick = values[g].data() + size_t{b} * words;
                auto &out = runs[run];
                out.Put(topology.Active[b]);
                if (grid.Type == AttributeType::Bool) {
                    out.Put(topology.Bricks[b]);
                    out.Put(brick, sizeof(BrickMask));
                    continue;
                }
                WithComponent(grid.Type, grid.Half, [&]<typename T>(T) {
                    const auto background = ComponentsOf<T>(grid.Background, grid.Type);
                    WriteNodeValues<T>(out, topology.Active[b], nullptr, reinterpret_cast<const T *>(brick), background.data(), AttributeComponents(grid.Type));
                });
            }
        });

        file.Put(std::string_view{unique_name});
        file.Put(std::string_view{std::format("Tree_{}{}{}", kind->Name, TreeSuffix, grid.Half ? HalfSuffix : std::string_view{})});
        file.Put(std::string_view{}); // The grid whose values this one shares
        const auto begin = int64_t(file.Bytes.size() + 3 * sizeof(int64_t));
        const auto first_brick = begin + int64_t(body.Bytes.size());
        auto end = first_brick;
        for (const auto &run : runs) end += int64_t(run.Bytes.size());
        file.Put(std::array{begin, first_brick, end});
        file.Bytes.append_range(body.Bytes);
        for (const auto &run : runs) file.Bytes.append_range(run.Bytes);
    }
    return std::move(file.Bytes);
}
} // namespace vdb
