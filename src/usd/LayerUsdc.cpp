#include "usd/LayerFormats.h"

#include "File.h"

#include <compression.h>

#include <algorithm>
#include <deque>
#include <format>
#include <ostream>
#include <ranges>
#include <set>
#include <unordered_map>

// The crate format of the AOUSD Core Specification 1.0.1, section 16.3, as OpenUSD's crateFile.cpp writes it.
namespace usd {
namespace {
enum class Crate : uint8_t {
    Bool = 1,
    UChar,
    Int,
    UInt,
    Int64,
    UInt64,
    Half,
    Float,
    Double,
    String,
    Token,
    AssetPath,
    Matrix2d,
    Matrix3d,
    Matrix4d,
    Quatd,
    Quatf,
    Quath,
    Vec2d,
    Vec2f,
    Vec2h,
    Vec2i,
    Vec3d,
    Vec3f,
    Vec3h,
    Vec3i,
    Vec4d,
    Vec4f,
    Vec4h,
    Vec4i,
    Dictionary,
    TokenListOp,
    StringListOp,
    PathListOp,
    ReferenceListOp,
    TokenVector = 41,
    Specifier,
    Variability = 44,
    VariantSelectionMap,
    TimeSamples,
    DoubleVector = 48,
    ValueBlock = 51,
    TimeCode = 56,
    PathExpression,
};

// The crate type of each storage type, indexed by the storage type.
constexpr std::array<Crate, UsdStorageUnsupported + 1> Crates{
    Crate::Bool, Crate::UChar, Crate::Int, Crate::UInt, Crate::Int64, Crate::UInt64, Crate::Half, Crate::Float, Crate::Double, Crate::TimeCode,
    Crate::Vec2i, Crate::Vec3i, Crate::Vec4i, Crate::Vec2h, Crate::Vec3h, Crate::Vec4h, Crate::Vec2f, Crate::Vec3f, Crate::Vec4f, Crate::Vec2d, Crate::Vec3d, Crate::Vec4d,
    Crate::Quath, Crate::Quatf, Crate::Quatd, Crate::Matrix2d, Crate::Matrix3d, Crate::Matrix4d,
    Crate::String, Crate::Token, Crate::TokenVector, Crate::AssetPath, Crate::PathExpression, Crate::Dictionary, Crate::ValueBlock
};

constexpr uint64_t ArrayBit = 1ull << 63u, InlinedBit = 1ull << 62u, CompressedBit = 1ull << 61u;
// LZ4's greatest input to one block.
constexpr size_t MaxBlockInput = 0x7E000000;
// An array of 32-bit integers with this many elements or more is written in the integer coding, as in OpenUSD's writer.
// The coding of n integers takes at most 5 + 34n / 8 bytes, and an array whose coding can exceed the one LZ4 block `Compress` writes is written as its elements.
constexpr size_t MinCompressedCount = 16, MaxCompressedCount = (MaxBlockInput - 5u) * 8u / 34u;
constexpr uint64_t Rep(Crate type, uint64_t payload, bool inlined = false, bool array = false) { return (array ? ArrayBit : 0) | (inlined ? InlinedBit : 0) | uint64_t(type) << 48u | payload; }

// An array this size or larger is written from its own storage rather than through the section buffer.
constexpr size_t DirectBytes = 1u << 14u;

// The file as segments of the buffer between the arrays written from their own storage.
struct Sink {
    std::vector<std::byte> Buffer{};
    struct Segment {
        size_t BufferEnd; // The buffer bytes before this array
        std::span<const std::byte> Array;
    };
    std::vector<Segment> Segments{};
    uint64_t Direct{0}; // The bytes of the arrays written so far

    uint64_t Tell() const { return Buffer.size() + Direct; }
    void Bytes(const void *data, size_t size) {
        const auto *b = static_cast<const std::byte *>(data);
        Buffer.insert(Buffer.end(), b, b + size);
    }
    template<typename T> void Put(const T &v) { Bytes(&v, sizeof v); }
    bool Failed{false}; // Whether a compression failed
    // The compressed bytes after their count.
    void Sized(const std::optional<std::vector<std::byte>> &bytes) {
        if (!bytes) {
            Failed = true;
            return;
        }
        Put(uint64_t(bytes->size()));
        Bytes(bytes->data(), bytes->size());
    }
    void Align(size_t alignment) { Buffer.resize(Buffer.size() + (alignment - Tell() % alignment) % alignment); }
    void Array(std::span<const std::byte> bytes) {
        if (bytes.size() < DirectBytes) return Bytes(bytes.data(), bytes.size());
        Segments.push_back({Buffer.size(), bytes});
        Direct += bytes.size();
    }
};

// LZ4 in OpenUSD's TfFastCompression form: a zero chunk count, then one LZ4 block.
// It is empty for data past one block's input or where the encoder fails.
std::optional<std::vector<std::byte>> Compress(std::span<const std::byte> data) {
    if (data.size() > MaxBlockInput) return {};
    // LZ4's worst case, with the 128 bytes libcompression needs at the least.
    std::vector<std::byte> out(1 + data.size() + data.size() / 255u + 16u + 128u);
    out[0] = std::byte{0};
    if (data.empty()) {
        // An empty block is one token of no literals.
        out[1] = std::byte{0};
        out.resize(2);
        return out;
    }
    const auto size = compression_encode_buffer(reinterpret_cast<uint8_t *>(out.data() + 1), out.size() - 1, reinterpret_cast<const uint8_t *>(data.data()), data.size(), nullptr, COMPRESSION_LZ4_RAW);
    if (size == 0) return {};
    out.resize(size + 1);
    return out;
}

// OpenUSD's integer coding of 32-bit integers: the most common difference, two bits per integer, and each other difference in the fewest bytes, then compressed.
std::optional<std::vector<std::byte>> CompressInts(std::span<const int32_t> values) {
    if (values.empty()) return Compress({});
    // The differences count in a map, and those that fit 16 bits in a table where the array is at least the table's size.
    constexpr size_t TableSize = 1u << 16u;
    std::vector<uint32_t> small(values.size() >= TableSize ? TableSize : 0);
    std::unordered_map<int32_t, uint32_t> large;
    int32_t previous = 0;
    for (const auto v : values) {
        const auto d = int32_t(uint32_t(v) - uint32_t(previous));
        if (!small.empty() && d >= INT16_MIN && d <= INT16_MAX) ++small[uint16_t(d)];
        else ++large[d];
        previous = v;
    }
    // Among the most common differences, the greatest.
    int32_t common = 0;
    uint32_t most = 0;
    const auto count = [&](int32_t d, uint32_t n) {
        if (n > most || (n == most && d > common)) common = d, most = n;
    };
    for (uint32_t i = 0; i < small.size(); ++i) count(int16_t(i), small[i]);
    for (const auto [d, n] : large) count(d, n);

    const size_t codes = (values.size() * 2 + 7) / 8;
    const auto coded = std::make_unique_for_overwrite<std::byte[]>(4 + codes + values.size() * 4);
    std::memcpy(coded.get(), &common, 4);
    auto *code_bytes = coded.get() + 4, *at = code_bytes + codes;
    std::memset(code_bytes, 0, codes);
    previous = 0;
    for (size_t i = 0; i < values.size(); ++i) {
        const auto d = int32_t(uint32_t(values[i]) - uint32_t(previous));
        previous = values[i];
        if (d == common) continue;
        const uint8_t code = d >= INT8_MIN && d <= INT8_MAX ? 1 : d >= INT16_MIN && d <= INT16_MAX ? 2 :
                                                                                                     3;
        const size_t size = code == 3 ? 4 : code;
        std::memcpy(at, &d, size);
        at += size;
        code_bytes[i / 4] |= std::byte(code << (2 * (i % 4)));
    }
    return Compress(std::span{coded.get(), at});
}

struct Writer {
    const Layer &L;
    Sink Out{};
    uint8_t Minor{8};
    std::vector<std::string_view> Tokens{};
    std::unordered_map<std::string_view, uint32_t> TokenIndex{};
    std::vector<uint32_t> Strings{};
    std::unordered_map<uint32_t, uint32_t> StringIndex{};
    // The path tree: each node's parent, element token, whether it is a property, and children in order.
    struct Node {
        uint32_t Parent, Token;
        bool Property;
        std::vector<uint32_t> Children{};
    };
    std::vector<Node> Paths{};
    std::unordered_map<uint64_t, uint32_t> PathIndex{};

    uint32_t Token(std::string_view text) {
        if (const auto found = TokenIndex.find(text); found != TokenIndex.end()) return found->second;
        const auto index = uint32_t(Tokens.size());
        Tokens.push_back(text);
        TokenIndex.emplace(text, index);
        return index;
    }
    // The token of a text no spec holds, kept in stable storage.
    uint32_t OwnedToken(std::string_view text) {
        if (const auto found = TokenIndex.find(text); found != TokenIndex.end()) return found->second;
        return Token(*Interned.emplace(text).first);
    }
    std::set<std::string, std::less<>> Interned{};
    uint32_t String(std::string_view text) { return StringOf(Token(text)); }
    uint32_t StringOf(uint32_t token) {
        if (const auto found = StringIndex.find(token); found != StringIndex.end()) return found->second;
        const auto index = uint32_t(Strings.size());
        Strings.push_back(token);
        StringIndex.emplace(token, index);
        return index;
    }

    uint32_t PathChild(uint32_t parent, uint32_t token, bool property) {
        const auto [found, inserted] = PathIndex.try_emplace(uint64_t(parent) << 32u | uint64_t(token) << 1u | uint64_t(property), uint32_t(Paths.size()));
        if (inserted) {
            Paths.push_back({parent, token, property});
            Paths[parent].Children.push_back(found->second);
        }
        return found->second;
    }
    // The path index of a path's text: prims, variant selections and a final property.
    uint32_t Path(std::string_view path) {
        uint32_t at = 0;
        size_t i = 1;
        while (i < path.size()) {
            const auto c = path[i];
            if (c == '/') {
                ++i;
                continue;
            }
            if (c == '.') {
                const auto name = path.substr(i + 1);
                return PathChild(at, OwnedToken(name), true);
            }
            const auto end = c == '{' ? path.find('}', i) + 1 : std::min({path.find_first_of("/.{", i), path.size()});
            at = PathChild(at, OwnedToken(path.substr(i, end - i)), false);
            i = end;
        }
        return at;
    }

    void Indices(std::span<const uint32_t> indices) {
        Out.Put(uint64_t(indices.size()));
        Out.Bytes(indices.data(), indices.size_bytes());
    }
    uint64_t TokenVector(std::span<const std::string> texts) {
        const auto at = Out.Tell();
        Out.Put(uint64_t(texts.size()));
        for (const auto &t : texts) Out.Put(Token(t));
        return Rep(Crate::TokenVector, at);
    }
    uint64_t TokenVector(std::span<const uint32_t> specs) {
        const auto at = Out.Tell();
        Out.Put(uint64_t(specs.size()));
        for (const auto s : specs) Out.Put(Token(L.Specs[s].Name));
        return Rep(Crate::TokenVector, at);
    }
    // A list op's header and its one list of items, prepended or explicit.
    void ListHeader(bool explicit_items, bool any) { Out.Put(uint8_t((explicit_items ? 1u : 0u) | (any ? (explicit_items ? 2u : 32u) : 0u))); }
    uint64_t PathListOp(std::span<const std::string> paths) {
        std::vector<uint32_t> indices;
        for (const auto &p : paths) indices.push_back(Path(p));
        const auto at = Out.Tell();
        ListHeader(true, !indices.empty());
        if (!indices.empty()) Indices(indices);
        return Rep(Crate::PathListOp, at);
    }
    // The empty path has an index outside the path tree.
    std::optional<uint32_t> Empty{};
    uint64_t ReferenceListOp(std::span<const ArcTarget> arcs) {
        std::vector<std::pair<uint32_t, uint32_t>> items;
        for (const auto &[asset, prim] : arcs) {
            if (prim.empty() && !Empty) Empty = uint32_t(Paths.size()), Paths.push_back({UINT32_MAX, 0, false});
            items.emplace_back(String(asset), prim.empty() ? *Empty : Path(prim));
        }
        const auto at = Out.Tell();
        ListHeader(false, true);
        Out.Put(uint64_t(items.size()));
        for (const auto &[asset, prim] : items) {
            Out.Put(asset);
            Out.Put(prim);
            Out.Put(0.0);
            Out.Put(1.0);
            Out.Put(uint64_t{0});
        }
        return Rep(Crate::ReferenceListOp, at);
    }

    // The reps of the values written, by the hash of their kind and bytes, so that equal values share one copy as in OpenUSD's writer.
    std::unordered_map<uint64_t, std::vector<std::tuple<uint64_t, std::span<const std::byte>, uint64_t>>> Written{};
    // The rep of the bytes of a kind, a rep's type and array bit, which `write` writes where no equal value was written.
    uint64_t Once(uint64_t kind, std::span<const std::byte> bytes, auto &&write) {
        auto &candidates = Written[std::hash<std::string_view>{}({reinterpret_cast<const char *>(bytes.data()), bytes.size()}) ^ kind];
        for (const auto &[k, b, rep] : candidates) {
            if (k == kind && b.size() == bytes.size() && std::memcmp(b.data(), bytes.data(), bytes.size()) == 0) return rep;
        }
        const auto rep = write();
        candidates.emplace_back(kind, bytes, rep);
        return rep;
    }
    // Writes an array's elements after its count, and returns the rep bit of the form they take.
    uint64_t Elements(Storage type, size_t count, std::span<const std::byte> bytes) {
        if ((type != UsdStorageInt && type != UsdStorageUInt) || count < MinCompressedCount || count > MaxCompressedCount) {
            Out.Array(bytes);
            return 0;
        }
        Out.Sized(CompressInts({reinterpret_cast<const int32_t *>(bytes.data()), count}));
        return CompressedBit;
    }
    // An array of flat elements, written once for equal arrays.
    uint64_t FlatArray(Storage storage, size_t count, std::span<const std::byte> bytes) {
        const auto type = Crates[storage];
        if (count == 0) return Rep(type, 0, false, true);
        return Once(Rep(type, 0, false, true), bytes, [&] {
            Out.Align(8);
            const auto at = Out.Tell();
            Out.Put(uint64_t(count));
            return Rep(type, at, false, true) | Elements(storage, count, bytes);
        });
    }
    // A value of any storage, written where it does not fit the rep.
    uint64_t Pack(const Value &v) {
        const auto type = Crates[v.Type];
        if (v.Type == UsdStorageDictionary) {
            if (v.Entries.empty()) return Rep(type, 0, true);
            return Dictionary(v.Entries);
        }
        if (v.Type == UsdStorageTokenList) return TokenVector(v.Texts);
        if (v.Type == UsdStorageUnsupported) return Rep(Crate::ValueBlock, 0, true);
        if (v.Type == UsdStorageTimeCode) Minor = std::max<uint8_t>(Minor, 9);
        if (v.Type == UsdStoragePathExpression) Minor = std::max<uint8_t>(Minor, 10);
        const bool text = v.Type == UsdStorageString || v.Type == UsdStorageToken || v.Type == UsdStorageAsset || v.Type == UsdStoragePathExpression;
        if (v.IsArray) {
            if (!text) return FlatArray(v.Type, v.Bytes.size() / size_t(v.Type == UsdStorageTimeCode ? 8 : UsdStorageSize(v.Type)), v.Bytes);
            if (v.Texts.empty()) return Rep(type, 0, false, true);
            Out.Align(8);
            const auto at = Out.Tell();
            Out.Put(uint64_t(v.Texts.size()));
            // An array's asset paths are strings, where a single one is a token.
            for (const auto &t : v.Texts) Out.Put(v.Type == UsdStorageToken ? Token(t) : String(t));
            return Rep(type, at, false, true);
        }
        if (text) {
            if (v.Type == UsdStorageString) return Rep(type, String(v.Texts.front()), true);
            if (v.Type == UsdStoragePathExpression) {
                const auto at = Out.Tell();
                Out.Put(String(v.Texts.front()));
                return Rep(type, at);
            }
            return Rep(type, Token(v.Texts.front()), true);
        }
        // Elements of four bytes or fewer are the rep's payload.
        if (v.Bytes.size() <= 4) {
            uint32_t payload = 0;
            std::memcpy(&payload, v.Bytes.data(), v.Bytes.size());
            return Rep(type, payload, true);
        }
        return Once(Rep(type, 0), v.Bytes, [&] {
            const auto at = Out.Tell();
            Out.Bytes(v.Bytes.data(), v.Bytes.size());
            return Rep(type, at);
        });
    }
    uint64_t Pack(const ArrayValue &a) { return FlatArray(a.Type, a.Count, {a.Bytes.get(), a.Count * size_t(UsdStorageSize(a.Type))}); }
    uint64_t Pack(const Datum &d) {
        return std::visit([&](const auto &v) { return Pack(v); }, d);
    }
    // Writes the distance past the data `write` writes, then that data, and returns what `write` returns.
    auto Nested(auto &&write) {
        const uint64_t start = Out.Tell();
        const size_t slot = Out.Buffer.size();
        Out.Put(int64_t{0});
        auto result = write();
        const auto distance = int64_t(Out.Tell() - start);
        std::memcpy(Out.Buffer.data() + slot, &distance, sizeof distance);
        return result;
    }
    // A dictionary of the `:` separated leaf paths, nested by their keys.
    uint64_t Dictionary(const std::map<std::string, Value> &entries) {
        const auto write = [&](this const auto &self, const DictionaryTree &tree) -> uint64_t {
            const auto at = Out.Tell();
            Out.Put(uint64_t(tree.Children.size()));
            for (const auto &[key, child] : tree.Children) {
                Out.Put(StringOf(OwnedToken(key)));
                Out.Put(Nested([&] { return child.Leaf ? Pack(*child.Leaf) : self(child); }));
            }
            return Rep(Crate::Dictionary, at);
        };
        return write(TreeOf(entries));
    }
    // The sample times of each attribute, kept while the reps of equal times point to them.
    std::deque<std::vector<double>> Times{};
    uint64_t TimeSamples(const std::map<double, Datum> &samples) {
        const auto at = Out.Tell();
        const auto &times = Times.emplace_back(std::from_range, samples | std::views::keys);
        Out.Put(Nested([&] {
            return Once(Rep(Crate::DoubleVector, 0), std::as_bytes(std::span{times}), [&] {
                const auto times_at = Out.Tell();
                Out.Put(uint64_t(times.size()));
                Out.Bytes(times.data(), times.size() * sizeof(double));
                return Rep(Crate::DoubleVector, times_at);
            });
        }));
        const auto reps = Nested([&] {
            std::vector<uint64_t> reps;
            for (const auto &[_, d] : samples) reps.push_back(Pack(d));
            return reps;
        });
        Out.Put(uint64_t(reps.size()));
        Out.Bytes(reps.data(), reps.size() * sizeof(uint64_t));
        return Rep(Crate::TimeSamples, at);
    }

    std::vector<std::pair<uint32_t, uint64_t>> Fields{};
    std::unordered_map<uint64_t, std::vector<uint32_t>> FieldIndex{};
    std::vector<int32_t> FieldSets{};
    struct SpecRecord {
        uint32_t Path, FieldSet, Type;
    };
    std::vector<SpecRecord> SpecRecords{};
    std::vector<int32_t> Current{};

    // The buffer size and segment count after the bootstrap or the last field's value, since a field's value is the only data written between fields.
    size_t Mark{88}, MarkSegments{0};
    // The field values written in the buffer, by the hash of their bytes and rep.
    struct Region {
        size_t Begin, Size;
        uint64_t Relative, Rep;
    };
    std::unordered_map<uint64_t, std::vector<Region>> Regions{};
    // The rep of the earlier field value with the same bytes, which takes the place of this one, as OpenUSD's writer shares equal values.
    uint64_t Shared(uint64_t rep) {
        const auto size = Out.Buffer.size() - Mark;
        if (size == 0 || Out.Segments.size() != MarkSegments || rep & InlinedBit) return rep;
        const auto *bytes = Out.Buffer.data() + Mark;
        // The rep with its offset taken from the start of the value's bytes.
        const auto relative = rep - (Out.Tell() - size);
        auto &candidates = Regions[std::hash<std::string_view>{}({reinterpret_cast<const char *>(bytes), size}) ^ relative];
        for (const auto &region : candidates) {
            if (region.Size == size && region.Relative == relative && std::memcmp(Out.Buffer.data() + region.Begin, bytes, size) == 0) {
                Out.Buffer.resize(Mark);
                return region.Rep;
            }
        }
        candidates.push_back({Mark, size, relative, rep});
        return rep;
    }
    void Field(std::string_view name, uint64_t value) {
        const auto rep = Shared(value);
        Mark = Out.Buffer.size();
        MarkSegments = Out.Segments.size();
        const auto token = Token(name);
        auto &candidates = FieldIndex[rep * 31u ^ token];
        for (const auto index : candidates) {
            if (Fields[index].first == token && Fields[index].second == rep) return Current.push_back(int32_t(index));
        }
        const auto index = uint32_t(Fields.size());
        Fields.emplace_back(token, rep);
        candidates.push_back(index);
        Current.push_back(int32_t(index));
    }
    void PrimFields(const Spec &spec) {
        if (spec.Type == SpecType::Prim) Field("specifier", Rep(Crate::Specifier, uint64_t(spec.Specifier), true));
        if (!spec.TypeName.empty()) Field("typeName", Rep(Crate::Token, Token(spec.TypeName), true));
        if (spec.ApiSchemas) {
            const auto at = Out.Tell();
            ListHeader(false, !spec.ApiSchemas->empty());
            if (!spec.ApiSchemas->empty()) TokenVector(*spec.ApiSchemas);
            Field("apiSchemas", Rep(Crate::TokenListOp, at));
        }
        if (!spec.References.empty()) Field("references", ReferenceListOp(spec.References));
        if (!spec.VariantSets.empty()) {
            const auto at = Out.Tell();
            ListHeader(false, true);
            Out.Put(uint64_t(spec.VariantSets.size()));
            for (const auto s : spec.VariantSets) Out.Put(String(L.Specs[s].Name));
            Field("variantSetNames", Rep(Crate::StringListOp, at));
        }
        if (!spec.VariantSelections.empty()) {
            const auto at = Out.Tell();
            Out.Put(uint64_t(spec.VariantSelections.size()));
            for (const auto &[set, variant] : spec.VariantSelections) {
                Out.Put(String(set));
                Out.Put(String(variant));
            }
            Field("variantSelection", Rep(Crate::VariantSelectionMap, at));
        }
    }

    // Writes the spec and its descendants, under their path's node.
    void Visit(uint32_t index, uint32_t node) {
        const auto &spec = L.Specs[index];
        Current.clear();
        switch (spec.Type) {
            case SpecType::PseudoRoot:
            case SpecType::Prim:
            case SpecType::Variant:
                if (spec.Type != SpecType::PseudoRoot) PrimFields(spec);
                if (!spec.Prims.empty()) Field("primChildren", TokenVector(spec.Prims));
                if (!spec.Properties.empty()) Field("properties", TokenVector(spec.Properties));
                if (!spec.VariantSets.empty()) Field("variantSetChildren", TokenVector(spec.VariantSets));
                break;
            case SpecType::Attribute:
                Field("typeName", Rep(Crate::Token, Token(spec.TypeName), true));
                if (spec.Custom) Field("custom", Rep(Crate::Bool, 1, true));
                if (spec.Uniform) Field("variability", Rep(Crate::Variability, 1, true));
                if (spec.Default) Field("default", Pack(*spec.Default));
                if (!spec.Samples.empty()) Field("timeSamples", TimeSamples(spec.Samples));
                if (spec.Paths) Field("connectionPaths", PathListOp(*spec.Paths));
                break;
            case SpecType::Relationship:
                if (spec.Custom) Field("custom", Rep(Crate::Bool, 1, true));
                Field("variability", Rep(Crate::Variability, 1, true));
                if (spec.Paths) Field("targetPaths", PathListOp(*spec.Paths));
                break;
            case SpecType::VariantSet:
                if (!spec.Variants.empty()) Field("variantChildren", TokenVector(spec.Variants));
                break;
        }
        for (const auto &[key, value] : spec.Metadata) Field(key, Pack(value));
        const auto set = int32_t(FieldSets.size());
        FieldSets.insert(FieldSets.end(), Current.begin(), Current.end());
        FieldSets.push_back(-1);
        constexpr uint32_t Types[]{7, 6, 1, 8, 11, 10};
        SpecRecords.push_back({node, uint32_t(set), Types[uint32_t(spec.Type)]});
        for (const auto child : spec.Properties) Visit(child, PathChild(node, Token(L.Specs[child].Name), true));
        for (const auto child : spec.Prims) Visit(child, PathChild(node, Token(L.Specs[child].Name), false));
        for (const auto set_index : spec.VariantSets) {
            const auto &set_spec = L.Specs[set_index];
            Visit(set_index, PathChild(node, OwnedToken(std::format("{{{}=}}", set_spec.Name)), false));
            for (const auto variant : set_spec.Variants) Visit(variant, PathChild(node, OwnedToken(std::format("{{{}={}}}", set_spec.Name, L.Specs[variant].Name)), false));
        }
    }

    std::vector<int32_t> PathIndices{}, ElementTokens{}, Jumps{};
    void Encode(uint32_t node, bool sibling) {
        const auto this_index = PathIndices.size();
        PathIndices.push_back(int32_t(node));
        ElementTokens.push_back(node == 0 ? int32_t(Token("")) : Paths[node].Property ? -int32_t(Paths[node].Token) :
                                                                                        int32_t(Paths[node].Token));
        Jumps.push_back(0);
        const auto &children = Paths[node].Children;
        for (size_t i = 0; i < children.size(); ++i) Encode(children[i], i + 1 < children.size());
        Jumps[this_index] = !children.empty() && sibling ? int32_t(PathIndices.size() - this_index) : sibling ? 0 :
            !children.empty()                                                                                 ? -1 :
                                                                                                                -2;
    }
};
} // namespace

std::optional<std::vector<std::span<const std::byte>>> CrateRuns(const Layer &layer, std::vector<std::byte> &buffer) {
    Writer w{.L = layer};
    // The bootstrap: identifier, version, table of contents offset and reserved words.
    w.Out.Buffer.resize(88);
    w.Token(";-)");
    w.Paths.push_back({0, 0, false});
    w.Visit(0, 0);
    struct Section {
        char Name[16];
        int64_t Start, Size;
    };
    std::vector<Section> sections;
    const auto section = [&](const char *name, auto &&write) {
        Section s{};
        std::strncpy(s.Name, name, 15);
        s.Start = int64_t(w.Out.Tell());
        write();
        s.Size = int64_t(w.Out.Tell()) - s.Start;
        sections.push_back(s);
    };
    // The path tree encodes in a depth-first order with each node's tokens known, so it encodes before the tokens are written.
    w.Encode(0, false);
    section("TOKENS", [&] {
        std::vector<std::byte> text;
        for (const auto t : w.Tokens) {
            text.insert(text.end(), reinterpret_cast<const std::byte *>(t.data()), reinterpret_cast<const std::byte *>(t.data()) + t.size());
            text.push_back(std::byte{0});
        }
        w.Out.Put(uint64_t(w.Tokens.size()));
        w.Out.Put(uint64_t(text.size()));
        w.Out.Sized(Compress(text));
    });
    section("STRINGS", [&] { w.Indices(w.Strings); });
    section("FIELDS", [&] {
        w.Out.Put(uint64_t(w.Fields.size()));
        std::vector<int32_t> tokens;
        std::vector<uint64_t> reps;
        for (const auto &[token, rep] : w.Fields) tokens.push_back(int32_t(token)), reps.push_back(rep);
        w.Out.Sized(CompressInts(tokens));
        w.Out.Sized(Compress(std::as_bytes(std::span{reps})));
    });
    section("FIELDSETS", [&] {
        w.Out.Put(uint64_t(w.FieldSets.size()));
        w.Out.Sized(CompressInts(w.FieldSets));
    });
    section("PATHS", [&] {
        w.Out.Put(uint64_t(w.Paths.size()));
        w.Out.Put(uint64_t(w.PathIndices.size()));
        w.Out.Sized(CompressInts(w.PathIndices));
        w.Out.Sized(CompressInts(w.ElementTokens));
        w.Out.Sized(CompressInts(w.Jumps));
    });
    section("SPECS", [&] {
        w.Out.Put(uint64_t(w.SpecRecords.size()));
        std::vector<int32_t> values(w.SpecRecords.size());
        for (const auto member : {&Writer::SpecRecord::Path, &Writer::SpecRecord::FieldSet, &Writer::SpecRecord::Type}) {
            std::ranges::transform(w.SpecRecords, values.begin(), [&](const auto &s) { return int32_t(s.*member); });
            w.Out.Sized(CompressInts(values));
        }
    });
    if (w.Out.Failed) return {};
    const auto toc = w.Out.Tell();
    w.Out.Put(uint64_t(sections.size()));
    w.Out.Bytes(sections.data(), sections.size() * sizeof(Section));
    std::memcpy(w.Out.Buffer.data(), "PXR-USDC", 8);
    const uint8_t version[8]{0, w.Minor, 0};
    std::memcpy(w.Out.Buffer.data() + 8, version, 8);
    std::memcpy(w.Out.Buffer.data() + 16, &toc, 8);

    buffer = std::move(w.Out.Buffer);
    std::vector<std::span<const std::byte>> runs;
    size_t at = 0;
    for (const auto &s : w.Out.Segments) {
        runs.emplace_back(buffer.data() + at, s.BufferEnd - at);
        runs.push_back(s.Array);
        at = s.BufferEnd;
    }
    runs.emplace_back(buffer.data() + at, buffer.size() - at);
    return runs;
}

bool WriteUsdc(const Layer &layer, const std::filesystem::path &path) {
    std::vector<std::byte> buffer;
    const auto runs = CrateRuns(layer, buffer);
    if (!runs) return false;
    return bool(File::WriteAtomic(path, [&](std::ostream &out) {
        for (const auto run : *runs) out.write(reinterpret_cast<const char *>(run.data()), std::streamsize(run.size()));
        return bool(out);
    }));
}
} // namespace usd
