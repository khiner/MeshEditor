#include "File.h"
#include "Parallel.h"
#include "RunSuites.h"
#include "TestPaths.h"
#include "TransformMath.h"
#include "numeric/MatrixMath.h"
#include "numeric/QuaternionMath.h"
#include "usd/Animation.h"
#include "usd/Geom.h"
#include "usd/Kept.h"
#include "usd/Layer.h"
#include "usd/Package.h"
#include "usd/Scene.h"
#include "usd/Stage.h"

#include <CommonCrypto/CommonDigest.h>
#include <compression.h>
#include <crt_externs.h>
#include <dlfcn.h>
#include <mach-o/dyld.h>
#include <spawn.h>
#include <sys/mman.h>
#include <sys/wait.h>

#include <charconv>
#include <cmath>
#include <fcntl.h>
#include <format>
#include <set>
#include <thread>

// The writer failure check rejects compression on its calling thread.
static thread_local bool RejectCompression = false;
extern "C" size_t compression_encode_buffer(uint8_t *dest, size_t capacity, const uint8_t *source, size_t size, void *scratch, compression_algorithm algorithm) {
    static const auto encode = reinterpret_cast<decltype(&compression_encode_buffer)>(dlsym(RTLD_NEXT, "compression_encode_buffer"));
    return RejectCompression ? 0u : encode(dest, capacity, source, size, scratch, algorithm);
}

using namespace boost::ut;

namespace {
const std::filesystem::path SourceDir{MESHEDITOR_SOURCE_DIR};
// The oracle's file of each corpus stage, which the build writes as `<path>.<status>`.
const std::filesystem::path OracleDir{MESHEDITOR_USD_ORACLE_DIR};

// Fields the dump shows in their own lines, and composition fields whose results it shows.
const std::set<std::string, std::less<>> PrimFields{
    "specifier",
    "typeName",
    "apiSchemas",
    "references",
    "payload",
    "inherits",
    "specializes",
    "variantSetNames",
    "variantSelection",
    "clips",
    "clipSets",
    "subLayers",
    "subLayerOffsets",
};
const std::set<std::string, std::less<>> PropertyFields{"typeName", "custom", "variability", "default", "timeSamples", "connectionPaths", "targetPaths", "spline"};
// Array elements dumped in full up to this count, and from each end beyond it.
constexpr size_t FullCount{16}, EndCount{3};
// Time samples dumped in full up to this count, and beyond it as their count, the hash of their lines, and the first and last.
constexpr size_t FullSamples{4};

// Adding zero clears the sign of a zero, which the crate format drops from integral values.
std::string Number(double x) { return std::isnan(x) ? "nan" : std::format("{:.17g}", x + 0.0); }

std::string Quote(std::string_view text) {
    std::string out{"\""};
    for (const char c : text) {
        if (c == '"' || c == '\\') out += std::format("\\{}", c);
        else if (c == '\n') out += "\\n";
        else if (uint8_t(c) < 0x20 || c == 0x7f) out += std::format("\\x{:02x}", uint8_t(c));
        else out += c;
    }
    return out + "\"";
}

// The first bytes of the digest in hex, as the oracle hashes.
std::string Hash(std::span<const std::byte> bytes) {
    std::array<uint8_t, CC_SHA256_DIGEST_LENGTH> digest;
    CC_SHA256(bytes.data(), CC_LONG(bytes.size()), digest.data());
    std::string hex;
    for (size_t i = 0; i < 8; ++i) hex += std::format("{:02x}", digest[i]);
    return hex;
}

// Calls `f` with the component type of the storage type, which is double for every type of no other component.
decltype(auto) WithComponent(usd::Storage storage, auto &&f) {
    switch (storage) {
        case UsdStorageBool: return f.template operator()<bool>();
        case UsdStorageUChar: return f.template operator()<uint8_t>();
        case UsdStorageInt:
        case UsdStorageInt2:
        case UsdStorageInt3:
        case UsdStorageInt4: return f.template operator()<int32_t>();
        case UsdStorageUInt: return f.template operator()<uint32_t>();
        case UsdStorageInt64: return f.template operator()<int64_t>();
        case UsdStorageUInt64: return f.template operator()<uint64_t>();
        case UsdStorageHalf:
        case UsdStorageHalf2:
        case UsdStorageHalf3:
        case UsdStorageHalf4:
        case UsdStorageQuath: return f.template operator()<usd::Half>();
        case UsdStorageFloat:
        case UsdStorageFloat2:
        case UsdStorageFloat3:
        case UsdStorageFloat4:
        case UsdStorageQuatf: return f.template operator()<float>();
        default: return f.template operator()<double>();
    }
}

template<typename T> T Load(const std::byte *data) {
    T value;
    std::memcpy(&value, data, sizeof(T));
    return value;
}

// The canonical text of a stage, in the form script/UsdOracle.py writes.
struct Dumper {
    std::filesystem::path RootDir;
    std::vector<usd::Prim> Chain{};
    std::map<std::string, uint32_t> Prototypes{};
    std::vector<std::string> Queue{};
    std::string Out{};

    void Line(std::string_view text) { (Out += text) += '\n'; }

    std::string Relative(std::string_view resolved) const {
        if (resolved.empty()) return {};
        const auto bracket = resolved.find('[');
        const std::filesystem::path outer{resolved.substr(0, bracket)};
        const auto inner = bracket == std::string_view::npos ? std::string_view{} : resolved.substr(bracket);
        return outer.lexically_normal().lexically_relative(RootDir).string() + std::string{inner};
    }

    std::string MapPath(std::string_view path) {
        if (!path.starts_with("/__Prototype_")) return std::string{path};
        const auto end = std::min(path.find_first_of("/.{[", 1), path.size());
        const std::string head{path.substr(0, end)};
        if (!Prototypes.contains(head)) {
            Prototypes.emplace(head, uint32_t(Prototypes.size()));
            Queue.push_back(head);
        }
        return std::format("<proto#{}>{}", Prototypes.at(head), path.substr(end));
    }

    size_t Count(const usd::Value &value) const {
        if (const auto size = UsdStorageSize(value.Type); size > 0) return value.Bytes.size() / size_t(size);
        if (value.Type == UsdStorageTimeCode) return value.Bytes.size() / sizeof(double);
        return value.Texts.size();
    }

    std::string Element(const usd::Value &value, size_t i) const {
        switch (value.Type) {
            case UsdStorageString:
            case UsdStorageToken:
            case UsdStorageTokenList:
            case UsdStoragePathExpression: return Quote(value.Texts[i]);
            case UsdStorageAsset: {
                auto resolved = Relative(value.Resolved[i]);
                if (value.Resolved[i].ends_with(']')) {
                    const auto member = usd::MapPackageMember(value.Resolved[i]);
                    resolved += " #" + (member ? Hash(member->Bytes) : std::string{"-"});
                }
                return resolved.empty() ? std::format("@{}@", value.Texts[i]) : std::format("@{}@ {}", value.Texts[i], resolved);
            }
            default: return WithComponent(value.Type, [&]<typename T>() {
                const size_t n = value.Type == UsdStorageTimeCode ? 1u : size_t(UsdStorageSize(value.Type)) / sizeof(T);
                std::string text;
                for (size_t c = 0; c < n; ++c) {
                    if (c > 0) text += ' ';
                    const auto x = Load<T>(value.Bytes.data() + (i * n + c) * sizeof(T));
                    if constexpr (std::same_as<T, bool>) text += x ? "1" : "0";
                    else if constexpr (std::integral<T>) text += std::to_string(x);
                    else text += Number(double(x));
                }
                return text;
            });
        }
    }

    // Floating components hash with the sign of their zeros cleared.
    std::string ArrayHash(const usd::Value &value) const {
        if (value.Texts.empty() || value.Type == UsdStorageTimeCode) {
            auto bytes = value.Bytes;
            WithComponent(value.Type, [&]<typename T>() {
                if constexpr (!std::integral<T>) {
                    for (size_t at = 0; at + sizeof(T) <= bytes.size(); at += sizeof(T)) {
                        const T x = Load<T>(bytes.data() + at) + T(0);
                        std::memcpy(bytes.data() + at, &x, sizeof(T));
                    }
                }
            });
            return Hash(bytes);
        }
        std::string bytes;
        for (const auto &text : value.Texts) (bytes += text) += '\0';
        return Hash(std::as_bytes(std::span{bytes}));
    }

    // A value with a declared type, with arrays as their count, hash and end elements.
    std::string Typed(const usd::Value &value) const {
        if (!value.IsArray) return Element(value, 0);
        const auto count = Count(value);
        std::string text = std::format("[{}] #{}", count, ArrayHash(value));
        for (size_t i = 0, n = 0; i < count; ++i, ++n) {
            if (count > FullCount && i == EndCount) {
                text += " | ...";
                i = count - EndCount;
            }
            text += n == 0 ? " " : " | ";
            text += Element(value, i);
        }
        return text;
    }

    // A metadata value, with arrays in full.
    std::string Loose(const usd::Value &value) const {
        if (value.Type == UsdStorageUnsupported) return "?";
        if (!value.IsArray) return Element(value, 0);
        const auto count = Count(value);
        std::string text = std::format("[{}]", count);
        for (size_t i = 0; i < count; ++i) (text += i == 0 ? " " : " | ") += Element(value, i);
        return text;
    }

    void Metadata(std::string_view indent, const auto &object, const auto &excluded) {
        for (const auto &key : usd::MetadataKeys(object)) {
            if (excluded.contains(key)) continue;
            const auto value = usd::Metadata(object, key);
            if (!value) {
                Line(std::format("{}meta {} = ?", indent, key));
            } else if (value->Type == UsdStorageDictionary) {
                if (value->Entries.empty()) Line(std::format("{}meta {} = {{}}", indent, key));
                for (const auto &[path, entry] : value->Entries) Line(std::format("{}meta {}:{} = {}", indent, key, path, Loose(entry)));
            } else {
                Line(std::format("{}meta {} = {}", indent, key, Loose(*value)));
            }
        }
    }

    void Samples(std::string_view indent, std::string_view label, std::vector<std::string> lines) {
        if (lines.size() > FullSamples) {
            std::string joined;
            for (const auto &line : lines) (joined += joined.empty() ? "" : "\n") += line;
            Line(std::format("{}{}s {} #{}", indent, label, lines.size(), Hash(std::as_bytes(std::span{joined}))));
            lines = {lines.front(), lines.back()};
        }
        for (const auto &line : lines) Line(std::format("{}{} {}", indent, label, line));
    }

    static std::string Matrix(const usd::Matrix4d &m) {
        std::string text;
        for (size_t i = 0; i < 16; ++i) (text += i == 0 ? "" : " ") += Number(m.Rows[i]);
        return text;
    }

    void Attribute(usd::Attribute attribute, std::string_view name) {
        Line(std::format("  attr {} {} {} custom={:d} authored={:d}", name, usd::TypeName(attribute), usd::IsUniform(attribute) ? "uniform" : "varying", usd::IsCustom(attribute), usd::IsAuthored(attribute)));
        Metadata("    ", attribute, PropertyFields);
        if (const auto value = usd::GetValue(attribute)) Line("    default = " + Typed(*value));
        std::vector<std::string> samples;
        for (const auto time : usd::TimeSamples(attribute)) {
            const auto value = usd::GetValue(attribute, time);
            samples.push_back(std::format("{} = {}", Number(time), value ? Typed(*value) : "-"));
        }
        Samples("    ", "sample", std::move(samples));
        if (const auto connections = usd::Connections(attribute); !connections.empty()) {
            std::string text{"    connections"};
            for (const auto &path : connections) (text += ' ') += MapPath(path);
            Line(text);
        }
    }

    void Relationship(usd::Relationship relationship, std::string_view name) {
        Line(std::format("  rel {} custom={:d} authored={:d}", name, usd::IsCustom(relationship), usd::IsAuthored(relationship)));
        Metadata("    ", relationship, PropertyFields);
        if (const auto targets = usd::Targets(relationship); !targets.empty()) {
            std::string text{"    targets"};
            for (const auto &path : targets) (text += ' ') += MapPath(path);
            Line(text);
        }
    }

    std::string Tokens(std::span<const std::string> tokens) const { return Typed(usd::Value{.Type = UsdStorageToken, .IsArray = true, .Texts = {tokens.begin(), tokens.end()}}); }

    // The lines of the schema rules MeshEditor computes for the last prim of the chain.
    void ComputedLines(usd::Prim prim) {
        if (usd::IsSchema(prim, "Gprim") || usd::IsSchema(prim, "GeomSubset")) {
            const auto bound = usd::BoundMaterial(Chain, usd::MaterialPurpose::Full);
            Line(std::format("~ material full {}", bound ? MapPath(usd::Path(*bound)) : "-"));
        }
        if (usd::IsSchema(prim, "Gprim")) {
            for (const auto &primvar : usd::PrimvarsOf(Chain)) Line(std::format("~ primvar {} {} {}", primvar.Name, primvar.Interpolation, MapPath(usd::Path(primvar.Owner))));
        }
        if (usd::IsSchema(prim, "SkelRoot")) {
            for (const auto &binding : usd::SkeletonBindings(Chain)) {
                Line(std::format("~ skeleton {} joints {}", MapPath(binding.Path), Tokens(binding.Joints)));
                for (const auto &target : binding.Targets) {
                    const auto mapper = !target.Joints ? "null" : target.JointMap.empty() ? "identity" :
                        std::ranges::contains(target.JointMap, -1)                        ? "sparse" :
                                                                                            "remap";
                    Line(std::format("~ skinned {} geomBind {} mapper {} joints {}", MapPath(target.Path), Matrix(target.GeomBind), mapper, target.Joints ? Tokens(*target.Joints) : "-"));
                }
            }
        }
    }

    void Prim(usd::Prim prim) {
        Chain.push_back(prim);
        static constexpr std::array Specifiers{"def", "over", "class"};
        const auto type = usd::TypeName(prim);
        Line(std::format("prim {} {} {}", MapPath(usd::Path(prim)), type.empty() ? "-" : type, Specifiers[usd::SpecifierOf(prim)]));
        if (const auto schemas = usd::ApiSchemas(prim); !schemas.empty()) {
            std::string text{"  schemas"};
            for (const auto &schema : schemas) (text += ' ') += schema;
            Line(text);
        }
        Metadata("  ", prim, PrimFields);
        auto sets = usd::VariantSets(prim);
        std::ranges::sort(sets);
        for (const auto &set : sets) {
            std::string names;
            for (const auto &name : usd::Variants(prim, set)) (names += names.empty() ? "" : " ") += name;
            Line(std::format("  variant {} [{}] = {}", set, names, usd::VariantSelection(prim, set).value_or("-")));
        }
        if (const auto prototype = usd::Prototype(prim)) Line("  instance " + MapPath(usd::Path(*prototype)));
        if (const auto transform = usd::LocalTransform(prim)) {
            if (usd::ResetsTransformStack(prim)) Line("  xform reset");
            Line("  xform default " + Matrix(*transform));
            std::set<double> times;
            for (const auto &attribute : usd::TransformAttributes(prim)) {
                if (attribute) times.insert_range(usd::TimeSamples(*attribute));
            }
            std::vector<std::string> samples;
            for (const auto time : times) samples.push_back(std::format("{} {}", Number(time), Matrix(*usd::LocalTransform(prim, time))));
            Samples("  ", "xform", std::move(samples));
        }
        auto names = usd::PropertyNames(prim);
        std::ranges::sort(names);
        for (const auto &name : names) {
            if (const auto attribute = usd::AttributeOf(prim, name)) Attribute(*attribute, name);
            else if (const auto relationship = usd::RelationshipOf(prim, name)) Relationship(*relationship, name);
        }
        ComputedLines(prim);
        for (const auto child : usd::Children(prim)) Prim(child);
        Chain.pop_back();
    }

    std::string Dump(const usd::Stage &stage) {
        const auto range = usd::TimeCodeRange(stage);
        Line(std::format("stage upAxis {} metersPerUnit {} timeCodesPerSecond {} range {} {}", usd::UpAxis(stage), Number(usd::MetersPerUnit(stage)), Number(usd::TimeCodesPerSecond(stage)), Number(range[0]), Number(range[1])));
        const auto default_prim = usd::DefaultPrim(stage);
        Line("  defaultPrim " + (default_prim ? usd::Path(*default_prim) : std::string{"-"}));
        const auto root = usd::Root(stage);
        Metadata("  ", root, PrimFields);
        for (const auto child : usd::Children(root)) Prim(child);
        for (size_t i = 0; i < Queue.size(); ++i) {
            const auto head = Queue[i];
            Line("prototype " + MapPath(head));
            const auto prototype = *usd::PrimAt(stage, head);
            Chain = {prototype};
            for (const auto child : usd::Children(prototype)) Prim(child);
            Chain.clear();
        }
        return std::move(Out);
    }
};

std::vector<std::string_view> Split(std::string_view text, char separator) {
    std::vector<std::string_view> parts;
    for (const auto part : std::views::split(text, separator)) parts.emplace_back(part.begin(), part.end());
    return parts;
}

// The dump without the lines of computed schema results.
std::string WithoutComputed(std::string_view text) {
    std::string out;
    for (const auto view : Split(text, '\n')) {
        if (!view.empty() && !view.starts_with('~')) (out += view) += '\n';
    }
    return out;
}

// The computed lines of the schema rules MeshEditor writes, each after the line of its prim.
// It leaves out the lines of prim types only USDKit's schemas define.
std::vector<std::string> SchemaLines(std::string_view dump) {
    constexpr std::array Computed{"~ material ", "~ primvar ", "~ skeleton ", "~ skinned "};
    std::vector<std::string> lines;
    std::string_view prim, attribute;
    bool kit_only{false};
    // The prim's own primvars the stage reads no value of, which the stage cannot tell a value of another type from a block.
    std::vector<std::string_view> unread;
    for (const auto line : Split(dump, '\n')) {
        if (line.starts_with("prim ")) {
            prim = line;
            kit_only = line.contains(" Preliminary_");
            unread.clear();
        } else if (line.starts_with("  attr primvars:")) {
            attribute = line.substr(16, line.find(' ', 16u) - 16u);
            if (line.contains("authored=1")) unread.push_back(attribute);
        } else if (line.starts_with("    default = ") || line.starts_with("    sample")) {
            std::erase(unread, attribute);
        } else if (line.starts_with("~ primvar ") && std::ranges::contains(unread, line.substr(10, line.find(' ', 10u) - 10u))) {
            continue;
        } else if (!kit_only && std::ranges::any_of(Computed, [&](std::string_view prefix) { return line.starts_with(prefix); })) {
            lines.push_back(std::format("{}\n  {}", prim, line));
        }
    }
    return lines;
}
// Equal lines, or lines whose words are equal or numbers within `tolerance` of the larger of their magnitudes and `floor`.
// With `hashes`, any two array hashes are alike.
bool SameNumbers(std::string_view expected, std::string_view actual, double tolerance, double floor, bool hashes) {
    auto expected_words = std::views::split(expected, ' '), actual_words = std::views::split(actual, ' ');
    auto a = expected_words.begin(), b = actual_words.begin();
    for (; a != expected_words.end() && b != actual_words.end(); ++a, ++b) {
        const std::string_view x{*a}, y{*b};
        if (x == y || (hashes && x.starts_with('#') && y.starts_with('#'))) continue;
        double u, v;
        if (std::from_chars(x.data(), x.data() + x.size(), u).ec != std::errc{} || std::from_chars(y.data(), y.data() + y.size(), v).ec != std::errc{}) return false;
        if (std::abs(u - v) > tolerance * std::max({std::abs(u), std::abs(v), floor})) return false;
    }
    return a == expected_words.end() && b == actual_words.end();
}
// The first lines where two runs of lines differ by `same`, empty when they agree.
std::string FirstDifference(const auto &expected, const auto &actual, auto &&same) {
    const auto [at_expected, at_actual] = std::ranges::mismatch(expected, actual, same);
    if (at_expected == expected.end() && at_actual == actual.end()) return {};
    return std::format("\n  {}\n  {}", at_expected == expected.end() ? "<end>" : *at_expected, at_actual == actual.end() ? "<end>" : *at_actual);
}

// The dump's lines of material surfaces and shader input sources outside prototypes, sorted.
std::vector<std::string> ReadShading(std::string_view dump) {
    std::vector<std::string> lines;
    for (const auto view : Split(dump, '\n')) {
        if ((!view.starts_with("~ surface ") && !view.starts_with("~ source ")) || view.contains("<proto#")) continue;
        // An input of several sources takes the first.
        const auto first = view.find(' ', view.find(' ', 10u) + 1u);
        lines.emplace_back(view.substr(0, first));
    }
    std::ranges::sort(lines);
    return lines;
}
// The shading lines of a stage as the oracle writes them: each material's surface, and the sources of each shader input.
std::vector<std::string> StageShading(const usd::Stage &stage) {
    const auto source_text = [](const usd::InputSource &source) -> std::string {
        if (const auto *property = std::get_if<usd::Property>(&source)) return std::format("{}.{}", usd::Path(property->Owner), property->Name);
        if (const auto *output = std::get_if<usd::ShaderOutput>(&source)) return std::format("{}.{}", usd::Path(output->Owner), output->Name);
        return "-";
    };
    std::vector<std::string> lines;
    for (const auto prim : usd::Descendants(usd::Root(stage))) {
        if (usd::IsSchema(prim, "Material")) {
            const auto surface = usd::SurfaceOf(prim);
            lines.push_back(std::format("~ surface {} {}", usd::Path(prim), surface ? source_text(*surface) : "-"));
        }
        if (!usd::IsSchema(prim, "Shader")) continue;
        for (const auto &name : usd::PropertyNames(prim)) {
            if (name.starts_with("inputs:") && usd::AttributeOf(prim, name)) lines.push_back(std::format("~ source {}.{} {}", usd::Path(prim), name, source_text(usd::SourceOf(prim, name))));
        }
    }
    std::ranges::sort(lines);
    return lines;
}

// A corpus stage with the status of its oracle file, which is empty for a stage the oracle has not dumped.
// A stage of status `ok` has a dump and one of status `unopened` is one OpenUSD cannot open.
// Stages the oracle excludes, crashed on or failed to dump have no reference and are left out.
struct Entry {
    std::string Path, Status;
};

// The stages of the corpus directories in path order.
std::vector<Entry> Manifest() {
    std::vector<Entry> entries;
    for (const auto *corpus : {"tests/fixtures/usd", "external/usd-assets", "external/usd-museum"}) {
        for (const auto &file : std::filesystem::recursive_directory_iterator{SourceDir / corpus}) {
            if (const auto extension = file.path().extension().string(); !std::ranges::contains(usd::StageExtensions, extension) && extension != ".mtlx") continue;
            auto &entry = entries.emplace_back(file.path().lexically_relative(SourceDir).string());
            for (const auto *status : {"ok", "unopened", "error", "crash", "excluded"}) {
                if (std::filesystem::exists(OracleDir / std::format("{}.{}", entry.Path, status))) entry.Status = status;
            }
        }
    }
    std::ranges::sort(entries, {}, &Entry::Path);
    return entries;
}

// The oracle's OpenUSD is newer than the one inside USDKit, and the read comparison leaves out what differs between the two builds.
// Stages that compose array edits, which only the oracle reads, and a stage with a negative time code rate, which the two map to layer times differently.
constexpr std::array<std::string_view, 3> VersionSkippedStages{
    "external/usd-museum/composition/edits/arrays/",
    "external/usd-museum/composition/edits/timed/",
    "external/usd-assets/test_assets/foundation/stage_configuration/timeCodesPerSecond/timeCodesPerSecond_-1.usda",
};
// Prim types only the oracle's schemas define.
const std::set<std::string, std::less<>> OracleOnlyTypes{"IrFkController", "IrSwitchController"};

// The dump lines both builds read alike.
// Unauthored properties of one build's schemas are left out, and the custom and variability flags of USDKit's own schemas.
// The MaterialX file format of USDKit authors stage metadata, which is left out of MaterialX stages.
std::vector<std::string> Comparable(std::string_view dump, bool materialx) {
    std::vector<std::string> lines;
    std::string type;
    bool skipping{false}, in_prims{false};
    for (const auto view : Split(dump, '\n')) {
        std::string line{view};
        if (line.starts_with("prim ")) {
            in_prims = true;
            const auto type_start = line.find(' ', 5) + 1;
            type = line.substr(type_start, line.find(' ', type_start) - type_start);
        }
        if (line.starts_with("  attr ") || line.starts_with("  rel ")) {
            const auto name_start = line.find(' ', 2) + 1;
            const std::string_view name{line.data() + name_start, line.find(' ', name_start) - name_start};
            const bool unauthored = line.ends_with("authored=0");
            // Schema properties only USDKit's schemas define.
            const bool kit_only = type.starts_with("Preliminary_") || name.starts_with("preliminary:");
            // Schema properties only the oracle's schemas define.
            const bool oracle_only = name == "model:cardVisibility" || (name.starts_with("collection:") && name.ends_with(":mode") && std::ranges::count(name, ':') == 2);
            skipping = OracleOnlyTypes.contains(type) || (unauthored && (oracle_only || kit_only));
            if (kit_only) {
                for (const auto *flag : {" uniform", " varying"}) {
                    if (const auto at = line.find(std::string{flag} + " custom="); at != std::string::npos) line.erase(at, std::string_view{flag}.size());
                }
                line[line.find("custom=") + 7] = '?';
            }
        } else if (!line.starts_with("    ")) {
            skipping = false;
        }
        if (materialx && !in_prims && (line.starts_with("  defaultPrim ") || line.starts_with("  meta "))) continue;
        if (!skipping && !line.empty()) lines.push_back(std::move(line));
    }
    return lines;
}

// Equal lines, or time-varying lines whose numbers agree to rounding.
// The two builds map a time through a layer offset with different rounding.
bool SameRead(std::string_view expected, std::string_view actual) {
    if (expected == actual) return true;
    const auto timed = [](std::string_view line) {
        const auto text = line.substr(line.find_first_not_of(' '));
        return text.starts_with("xform ") || text.starts_with("sample ");
    };
    return timed(expected) && timed(actual) && SameNumbers(expected, actual, 1e-12, 0.0, false);
}

// The work of reading a stage, estimated from its oracle dump as its size plus the array elements of every value.
size_t ReadCost(const Entry &entry) {
    if (entry.Status != "ok") return 0;
    const auto dump = WithoutComputed(File::ReadAsString(OracleDir / (entry.Path + ".ok")).value_or(""));
    size_t cost{dump.size()}, samples{1};
    for (const auto line : Split(dump, '\n')) {
        // A summarized run of samples shows its first and last.
        if (line.starts_with("    samples ")) {
            std::from_chars(line.data() + 12, line.data() + line.size(), samples);
            samples = std::max<size_t>(samples / 2, 1);
            continue;
        }
        if (const auto at = line.find(" = ["); at != std::string_view::npos) {
            size_t count{0};
            std::from_chars(line.data() + at + 4, line.data() + line.size(), count);
            cost += count * samples;
        }
        if (!line.starts_with("    sample ")) samples = 1;
    }
    return cost;
}

// A prim of a dump: its type, local transform, attribute default values and first sample values, and computed lines.
struct DumpPrim {
    std::string Type, Xform, Instance, DisplayName;
    bool Reset{false};
    std::map<std::string, std::string, std::less<>> Defaults, FirstSamples;
    std::vector<std::string> Computed;
};
std::map<std::string, DumpPrim, std::less<>> DumpPrims(std::string_view dump) {
    std::map<std::string, DumpPrim, std::less<>> prims;
    DumpPrim *prim = nullptr;
    std::string attribute;
    for (const auto line : Split(dump, '\n')) {
        if (line.starts_with("prim ")) {
            const auto path_end = line.find(' ', 5u);
            prim = &prims[std::string{line.substr(5u, path_end - 5u)}];
            prim->Type = line.substr(path_end + 1u, line.find(' ', path_end + 1u) - path_end - 1u);
            attribute.clear();
        } else if (!prim) {
            continue;
        } else if (line.starts_with("  instance ")) {
            prim->Instance = line.substr(11u);
        } else if (line.starts_with("  meta displayName = \"")) {
            prim->DisplayName = line.substr(22u, line.size() - 23u);
        } else if (line.starts_with("  xform reset")) {
            prim->Reset = true;
        } else if (line.starts_with("  xform default ")) {
            prim->Xform = line.substr(16u);
        } else if (line.starts_with("  attr ")) {
            attribute = line.substr(7u, line.find(' ', 7u) - 7u);
        } else if (line.starts_with("    default = ") && !attribute.empty()) {
            prim->Defaults.emplace(attribute, line.substr(14u));
        } else if (line.starts_with("    sample ") && !attribute.empty()) {
            prim->FirstSamples.emplace(attribute, line.substr(line.find(" = ") + 3u));
        } else if (line.starts_with("~ ")) {
            prim->Computed.emplace_back(line);
        } else if (!line.starts_with("    ")) {
            attribute.clear();
        }
    }
    return prims;
}
// The dump path of a prim, which for a prim below an instance is the path of its prototype's prim.
// A prototype's path takes the dump's label of the prototype of an instance outside prototypes.
std::string DumpPath(const std::map<std::string, DumpPrim, std::less<>> &prims, const usd::Stage &stage, std::string path) {
    if (path.starts_with("/__Prototype_")) {
        const auto end = std::min(path.find('/', 1u), path.size());
        for (const auto &[instance, prim] : prims) {
            if (prim.Instance.empty() || instance.starts_with('<')) continue;
            const auto at = usd::PrimAt(stage, instance);
            const auto prototype = at ? usd::Prototype(*at) : std::nullopt;
            if (prototype && usd::Path(*prototype) == std::string_view{path}.substr(0, end)) return prim.Instance + path.substr(end);
        }
        return path;
    }
    for (size_t end = path.size(); end > 0; end = path.rfind('/', end - 1u)) {
        const auto found = prims.find(std::string_view{path}.substr(0, end));
        if (found == prims.end()) continue;
        if (end == path.size()) return path;
        if (!found->second.Instance.empty()) return DumpPath(prims, stage, found->second.Instance + path.substr(end));
    }
    return path;
}
// The count of an array default `[count] #hash ...`, and its hash.
std::pair<size_t, std::string_view> CountAndHash(std::string_view text) {
    if (!text.starts_with('[')) return {0u, {}};
    size_t count = 0;
    std::from_chars(text.data() + 1, text.data() + text.size(), count);
    const auto hash = text.find('#');
    return {count, hash == std::string_view::npos ? std::string_view{} : text.substr(hash + 1u, 16u)};
}

// The row-vector matrices of a run of numbers, sixteen each.
std::vector<std::array<double, 16>> ParseMatrices(std::string_view text) {
    std::vector<std::array<double, 16>> matrices;
    size_t k = 0;
    for (const auto part : std::views::split(text, ' ')) {
        if (k % 16 == 0) matrices.emplace_back();
        const std::string_view word{part.begin(), part.end()};
        std::from_chars(word.data(), word.data() + word.size(), matrices.back()[k++ % 16]);
    }
    return matrices;
}
// How the matrix differs from a dump's row-vector matrix converted to MeshEditor's frame, empty when they agree within the tolerance relative to the larger of 1 and each element.
// The conversion is C M C⁻¹ with C = s A, column-major as the row-vector matrix's rows.
std::string MatrixDifference(const numeric::mat4 &actual, std::span<const std::array<double, 16>> dump, bool z_up, double scale, double tolerance = 1e-4) {
    if (dump.size() != 1) return std::format("holds {} matrices where one is expected", dump.size());
    const auto &m = dump.front();
    for (int c = 0; c < 4; ++c) {
        for (int r = 0; r < 4; ++r) {
            const auto at = [&](int cc, int rr) {
                if (!z_up) return m[cc * 4 + rr];
                constexpr std::array from{0, 2, 1, 3};
                constexpr std::array sign{1.0, 1.0, -1.0, 1.0};
                return sign[cc] * sign[rr] * m[from[cc] * 4 + from[rr]];
            };
            const double expected = at(c, r) * (c == 3 && r < 3 ? scale : 1.0);
            if (std::abs(expected - actual[c][r]) > tolerance * std::max(1.0, std::abs(expected))) return std::format("[{}][{}] is {} where the dump gives {}", c, r, actual[c][r], expected);
        }
    }
    return {};
}
// A channel's value at the time, interpolated linearly, with rotations spherically, and held past its ends.
std::vector<float> Evaluate(const usd::Channel &channel, float seconds) {
    const auto n = channel.Values.size() / channel.Times.size();
    const auto key = [&](size_t k) { return std::span{channel.Values}.subspan(k * n, n); };
    const auto next = std::ranges::upper_bound(channel.Times, seconds) - channel.Times.begin();
    if (next == 0) return std::ranges::to<std::vector>(key(0));
    if (size_t(next) == channel.Times.size()) return std::ranges::to<std::vector>(key(next - 1));
    const auto a = key(next - 1), b = key(next);
    const float t = (seconds - channel.Times[next - 1]) / (channel.Times[next] - channel.Times[next - 1]);
    if (channel.Field == usd::ChannelField::Rotation) {
        const auto q = Slerp(numeric::quat{a[3], a[0], a[1], a[2]}, numeric::quat{b[3], b[0], b[1], b[2]}, t);
        return {q.x, q.y, q.z, q.w};
    }
    std::vector<float> value(n);
    for (size_t i = 0; i < n; ++i) value[i] = a[i] + (b[i] - a[i]) * t;
    return value;
}
// The transform at the time of a joint or node's translation, rotation and scale channels, each of which holds its rest value when absent.
numeric::mat4 TransformAt(const Transform &rest, std::span<const usd::Channel *const, 3> channels, float seconds) {
    auto transform = rest;
    if (channels[0]) {
        const auto v = Evaluate(*channels[0], seconds);
        transform.P = {v[0], v[1], v[2]};
    }
    if (channels[1]) {
        const auto v = Evaluate(*channels[1], seconds);
        transform.R = numeric::quat{v[3], v[0], v[1], v[2]};
    }
    if (channels[2]) {
        const auto v = Evaluate(*channels[2], seconds);
        transform.S = {v[0], v[1], v[2]};
    }
    return ToMatrix(transform);
}

// How the scene's skeletons, skins and transform channels differ from the dump's joint poses and influences and the stage's local transforms, empty when they agree.
// Each skeleton of the dump is read, and its joint order equals the dump's, and its bind transforms, rest transforms and joint local transforms at each time its animation samples equal the dump's converted.
// Each skin's stage joint indices and weights, with constant ones repeated at every point and each index through the read's remap to the skeleton's joints, hash as the dump's influences.
// Each skin holds every one of those influences on the skeleton's joints at each point in order, normalized, and each skinned mesh of the dump is a skin or reported by its path.
// Each node's transform at each time its transform operations sample equals the stage's local transform at that time converted.
std::string AnimationDifference(std::string_view dump, const usd::Stage &stage, const usd::Scene &scene, auto &&dump_path) {
    const bool z_up = usd::UpAxis(stage) == "Z";
    const double scale = usd::MetersPerUnit(stage);
    std::map<std::string, std::vector<std::pair<std::string, std::string>>, std::less<>> poses;
    std::map<std::string, std::string, std::less<>> joints, influences;
    for (const auto line : Split(dump, '\n')) {
        if (line.starts_with("~ pose ")) {
            const auto rest = line.substr(7u);
            const auto path_end = rest.find(' '), label_end = rest.find(' ', path_end + 1u);
            poses[std::string{rest.substr(0, path_end)}].emplace_back(rest.substr(path_end + 1u, label_end - path_end - 1u), rest.substr(label_end + 1u));
        } else if (line.starts_with("~ skeleton ") && line.contains(" joints ")) {
            const auto rest = line.substr(11u);
            joints.emplace(rest.substr(0, rest.find(' ')), rest.substr(rest.find(" joints ") + 8u));
        } else if (line.starts_with("~ influences ")) {
            const auto rest = line.substr(13u);
            influences.emplace(rest.substr(0, rest.find(' ')), rest.substr(rest.find(' ') + 1u));
        }
    }
    const auto &animation = scene.Animation;
    const auto find = [&](const auto &map, const std::string &path) {
        auto found = map.find(path);
        return found != map.end() ? found : map.find(dump_path(path));
    };
    // A skeleton outside the dump binds no mesh, so the oracle computes nothing of it.
    for (const auto &[path, _] : joints) {
        if (!path.starts_with('<') && !std::ranges::contains(animation.Skeletons, path, &usd::SceneSkeleton::Path)) return std::format("skeleton {} of the dump is not read", path);
    }
    for (const auto &skeleton : animation.Skeletons) {
        const auto fail = [&](std::string_view what) { return std::format("skeleton {} {}", skeleton.Path, what); };
        const auto order = find(joints, skeleton.Path);
        if (order == joints.end()) continue;
        std::string joint_bytes;
        for (const auto &joint : skeleton.Joints) (joint_bytes += joint) += '\0';
        if (const auto [count, hash] = CountAndHash(order->second); count != skeleton.Joints.size() || hash != Hash(std::as_bytes(std::span{joint_bytes}))) return fail("joints differ from the dump's");
        const auto pose = find(poses, skeleton.Path);
        if (pose == poses.end()) return fail("has no pose in the dump");
        std::vector<std::array<const usd::Channel *, 3>> channels(skeleton.Joints.size());
        for (const auto &channel : skeleton.Channels) channels[channel.Owner][uint32_t(channel.Field)] = &channel;
        for (const auto &[label, text] : pose->second) {
            const auto matrices = ParseMatrices(text);
            if (matrices.size() != skeleton.Joints.size()) return fail(std::format("{} holds {} matrices for {} joints", label, matrices.size(), skeleton.Joints.size()));
            double time{0};
            std::from_chars(label.data(), label.data() + label.size(), time);
            for (uint32_t j = 0; j < skeleton.Joints.size(); ++j) {
                const auto actual = label == "bind" ? usd::ToMat4(skeleton.Bind[j]) :
                    label == "rest"                 ? ToMatrix(skeleton.Rest[j]) :
                                                      TransformAt(skeleton.Rest[j], channels[j], animation.Time.Seconds(time));
                if (auto difference = MatrixDifference(actual, std::span{matrices}.subspan(j, 1), z_up, scale); !difference.empty()) return fail(std::format("{} joint {} {}", label, skeleton.Joints[j], difference));
            }
        }
    }
    std::vector<usd::SkeletonBinding> bindings;
    for (const auto prim : usd::Children(usd::Root(stage))) bindings.append_range(usd::SkeletonBindings(std::array{prim}));
    std::set<std::string_view> skinned;
    for (const auto &skin : animation.Skins) {
        const auto &path = scene.Meshes[skin.Mesh].Path;
        const auto found = find(influences, path);
        if (found == influences.end()) return std::format("skin {} is no skin of the dump", path);
        skinned.insert(found->first);
        const usd::SkeletonBinding *binding = nullptr;
        const usd::SkinTarget *target = nullptr;
        for (const auto &b : bindings) {
            if (const auto t = std::ranges::find(b.Targets, path, &usd::SkinTarget::Path); t != b.Targets.end()) std::tie(binding, target) = std::pair{&b, &*t};
        }
        if (!target) return std::format("skin {} is no skinned prim of the stage", path);
        const auto primvars = usd::PrimvarsOf(std::span{&target->Target, 1u});
        const auto indices = std::ranges::find(primvars, std::string_view{"skel:jointIndices"}, &usd::Primvar::Name), weights = std::ranges::find(primvars, std::string_view{"skel:jointWeights"}, &usd::Primvar::Name);
        if (indices == primvars.end() || weights == primvars.end()) return std::format("skin {} lacks joint indices or weights", path);
        const auto index_array = usd::GetArray<int32_t>(indices->Value);
        const auto weight_array = usd::GetArray<float>(weights->Value);
        if (!index_array || !weight_array) return std::format("skin {} holds joint indices or weights of another type than int and float arrays", path);
        const auto n = std::max(indices->ElementSize, 1u);
        const bool constant = indices->Interpolation == "constant";
        const auto joint_count = uint32_t(target->Joints ? target->Joints->size() : binding->Joints.size());
        const auto groups = skin.Deform.Groups;
        const auto points = skin.Deform.Joints.size() / groups;
        if (skin.Joints != target->JointMap) return std::format("skin {} holds joints other than its skeleton joints", path);
        if (groups != (n + 3u) / 4u || points != scene.Meshes[skin.Mesh].Data.Positions.size() || skin.Deform.Weights.size() != points * groups) return std::format("skin {} holds {} influences for {} points", path, skin.Deform.Joints.size(), scene.Meshes[skin.Mesh].Data.Positions.size());
        std::vector<int32_t> joints;
        std::vector<float> joint_weights;
        std::vector<uvec4> held_joints(groups);
        std::vector<vec4> held_weights(groups);
        for (size_t p = 0; p < points; ++p) {
            std::ranges::fill(held_joints, uvec4{0});
            std::ranges::fill(held_weights, vec4{0});
            for (uint32_t k = 0, held = 0; k < n; ++k) {
                const auto from = (constant ? 0u : p * n) + k;
                joints.push_back(usd::SkeletonJoint(index_array->Elements[from], joint_count, target->JointMap));
                joint_weights.push_back(weight_array->Elements[from] + 0.f);
                if (joints.back() >= 0) {
                    held_joints[held / 4u][held % 4u] = uint32_t(index_array->Elements[from]);
                    held_weights[held / 4u][held % 4u] = joint_weights.back();
                    ++held;
                }
            }
            NormalizeWeights(held_weights);
            if (!std::ranges::equal(held_joints, std::span{skin.Deform.Joints}.subspan(p * groups, groups)) || !std::ranges::equal(held_weights, std::span{skin.Deform.Weights}.subspan(p * groups, groups))) return std::format("skin {} point {} holds influences other than its own", path, p);
        }
        const auto actual = std::format("{} {} {}", n, Hash(std::as_bytes(std::span{joints})), Hash(std::as_bytes(std::span{joint_weights})));
        if (actual != found->second) return std::format("skin {} influences read {} where the dump gives {}", path, actual, found->second);
    }
    for (const auto &[path, _] : influences) {
        const auto prim = path.starts_with('<') ? std::nullopt : usd::PrimAt(stage, path);
        if (skinned.contains(path) || !prim || usd::TypeName(*prim) != "Mesh") continue;
        if (!std::ranges::any_of(scene.Problems, [&](const std::string &problem) { return problem.contains(path); })) return std::format("skinned mesh {} of the dump is neither skinned nor reported", path);
    }
    std::map<uint32_t, std::array<const usd::Channel *, 3>> node_channels;
    for (const auto &channel : animation.Channels) {
        if (channel.Field <= usd::ChannelField::Scale) node_channels[channel.Owner][uint32_t(channel.Field)] = &channel;
    }
    for (uint32_t n = 0; n < scene.Nodes.size(); ++n) {
        const auto &node = scene.Nodes[n];
        const auto *mesh = std::get_if<uint32_t>(&node.Content);
        const auto prim = usd::PrimAt(stage, node.Path);
        if (!prim || usd::ResetsTransformStack(*prim) || (mesh && scene.Meshes[*mesh].Skin != usd::NoIndex)) continue;
        bool resampled = false;
        const auto times = usd::SampleTimes(usd::TransformAttributes(*prim), animation.Time, resampled);
        const auto found = node_channels.find(n);
        const std::array<const usd::Channel *, 3> channels = found == node_channels.end() ? std::array<const usd::Channel *, 3>{} : found->second;
        for (size_t k = 0; k < times.size(); ++k) {
            // A jump keys its two sides at the same seconds, and the later key holds from them.
            const auto t = times[k];
            if (k + 1u < times.size() && animation.Time.Seconds(times[k + 1u]) == animation.Time.Seconds(t)) continue;
            const auto local = usd::LocalTransform(*prim, t);
            if (!local) continue;
            const auto expected = std::bit_cast<std::array<double, 16>>(local->Rows);
            if (auto difference = MatrixDifference(TransformAt(ToTransform(node.Transform), channels, animation.Time.Seconds(t)), std::span{&expected, 1}, z_up, scale); !difference.empty()) return std::format("{} transform at {} {}", node.Path, t, difference);
        }
    }
    return {};
}

double Num(std::string_view word) {
    if (word == "inf") return INFINITY;
    if (word == "-inf") return -INFINITY;
    double value{0};
    std::from_chars(word.data(), word.data() + word.size(), value);
    return value;
}
bool Near(double expected, double actual) { return expected == actual || std::abs(expected - actual) <= 1e-4 * std::max({std::abs(expected), std::abs(actual), 1.0}); }
std::string_view LastName(std::string_view path) { return path.substr(path.rfind('/') + 1u); }

// How the scene's physics differs from the `~ physics` lines of the oracle's UsdPhysics parse, empty when they agree.
// Positions compare in the stage's frame and units, limits and drive targets in the owner frame of the stage's body0 frame, and shape sizes where the parse's sizes hold no scale.
std::string PhysicsDifference(const std::map<std::string, DumpPrim, std::less<>> &prims, const usd::Scene &scene, const usd::Stage &stage) {
    const auto &physics = scene.Physics;
    const double scale = usd::MetersPerUnit(stage), kilograms = usd::KilogramsPerUnit(stage);
    const bool z_up = usd::UpAxis(stage) == "Z";
    const auto unconvert = [&](numeric::vec3 p) { return z_up ? numeric::vec3{p.x, -p.z, p.y} : p; };
    const auto convert = [&](std::array<double, 3> p) { return z_up ? numeric::vec3{p[0], p[2], -p[1]} : numeric::vec3{p[0], p[1], p[2]}; };
    std::map<std::string, uint32_t, std::less<>> node_of;
    for (uint32_t n = 0; n < scene.Nodes.size(); ++n) {
        if (scene.Nodes[n].Prototype == usd::NoIndex) node_of.emplace(scene.Nodes[n].Path, n);
    }
    const auto world = [&](uint32_t node) {
        numeric::mat4 m{1.f};
        for (; node != usd::NoIndex; node = scene.Nodes[node].Parent) m = scene.Nodes[node].Transform * m;
        return m;
    };
    const auto body_path = [&](uint32_t node) -> std::string {
        for (; node != usd::NoIndex; node = scene.Nodes[node].Parent) {
            if (std::ranges::any_of(physics.Bodies, [&](const usd::PhysicsBody &b) { return b.Node == node; })) return scene.Nodes[node].Path;
        }
        return "-";
    };
    // A joint's body is the body of its frame's node, else the node as a static collider, as UsdPhysics resolves it.
    const auto joint_body_path = [&](uint32_t node) {
        const auto body = body_path(node);
        return body == "-" && std::ranges::contains(physics.Colliders, node, &usd::PhysicsCollider::Node) ? scene.Nodes[node].Path : body;
    };
    const auto material_line = [&](std::string_view path) -> std::vector<std::string_view> {
        const auto found = prims.find(path);
        if (found == prims.end()) return {};
        for (const auto &line : found->second.Computed) {
            if (line.starts_with("~ physics material ")) return Split(line, ' ');
        }
        return {};
    };
    // A collision group's name is its display name.
    const auto group_name = [&](std::string_view group) -> std::string_view {
        const auto found = prims.find(group);
        return found == prims.end() || found->second.DisplayName.empty() ? LastName(group) : std::string_view{found->second.DisplayName};
    };
    // A scene that holds MeshEditor's collision systems gives each collider the filter of one of its groups, named as the group.
    const bool held = std::ranges::any_of(prims, [](const auto &entry) { return entry.second.Defaults.contains("mesheditor:collisionSystems"); });
    bool scene_seen{false};
    // The nodes each body, collider and articulation prim stands for in filtered pairs, and the filtered pairs of each prim.
    // A prim's body or collider node is the one the scene reads for it, and an articulation's are its bodies' nodes.
    std::map<std::string_view, std::set<uint32_t>, std::less<>> pair_nodes;
    std::map<std::string_view, std::vector<std::string_view>, std::less<>> filtered;
    for (const auto &[path, prim] : prims) {
        for (const auto &line : prim.Computed) {
            if (!line.starts_with("~ physics ")) continue;
            const auto w = Split(line, ' ');
            const auto fail = [&](std::string_view what) { return std::format("{} {}: {}", path, what, line); };
            const auto at = [&](std::string_view key) { return size_t(std::ranges::find(w, key) - w.begin()); };
            const auto node = node_of.find(path);
            if (w[2] == "scene" && !std::exchange(scene_seen, true)) {
                const std::array<double, 3> direction{Num(w[4]), Num(w[5]), Num(w[6])};
                const double magnitude = Num(w[7]);
                const auto down = direction == std::array<double, 3>{0, 0, 0} ? numeric::vec3{0, -1, 0} : Normalize(convert(direction));
                const auto expected = down * float(magnitude < 0 ? 9.81 : magnitude * scale);
                if (!physics.Gravity || std::ranges::any_of(std::array{0u, 1u, 2u}, [&](uint32_t i) { return !Near(expected[i], (*physics.Gravity)[i]); })) return fail("gravity differs");
            } else if (w[2] == "body") {
                const auto body = node == node_of.end() ? physics.Bodies.end() : std::ranges::find(physics.Bodies, node->second, &usd::PhysicsBody::Node);
                if ((body != physics.Bodies.end()) != (w[4] == "1")) return fail("body presence differs");
                if (body != physics.Bodies.end() && body->Motion.IsKinematic != (w[6] == "1")) return fail("kinematic differs");
                if (body != physics.Bodies.end()) pair_nodes[path].insert(body->Node);
            } else if (w[2] == "collider") {
                const auto collider = std::ranges::find(physics.Colliders, path, &usd::PhysicsCollider::Path);
                if ((collider != physics.Colliders.end()) != (w[at("enabled") + 1u] == "1")) return fail("collider presence differs");
                if (collider == physics.Colliders.end()) continue;
                pair_nodes[path].insert(collider->Node);
                const auto kind = w[3];
                const std::array<double, 3> local_scale{Num(w[at("scale") + 1u]), Num(w[at("scale") + 2u]), Num(w[at("scale") + 3u])};
                const bool unscaled = local_scale == std::array<double, 3>{1, 1, 1};
                const auto &shape = collider->Shape;
                bool same_kind{false};
                if (kind == "SphereShape") same_kind = std::holds_alternative<physics::Sphere>(shape) && (!unscaled || Near(Num(w[4]) * scale, std::get<physics::Sphere>(shape).Radius));
                else if (kind == "CubeShape") {
                    same_kind = std::holds_alternative<physics::Box>(shape);
                    // The parse's half extents carry the world scale, and the box's size is in its node's frame.
                    const auto half = convert({Num(w[4]) / local_scale[0], Num(w[5]) / local_scale[1], Num(w[6]) / local_scale[2]});
                    if (same_kind) {
                        const auto size = std::get<physics::Box>(shape).Size;
                        for (uint32_t i = 0; i < 3; ++i) same_kind = same_kind && Near(std::abs(half[i]) * 2.0 * scale, size[i]);
                    }
                } else if (kind == "CapsuleShape" || kind == "CylinderShape" || kind == "ConeShape") {
                    const double radius = Num(w[5]) * scale, height = Num(w[6]) * 2.0 * scale;
                    const auto check = [&](const auto &s, double top) { return !unscaled || (Near(radius, s.RadiusBottom) && Near(top, s.RadiusTop) && Near(height, s.Height)); };
                    if (kind == "CapsuleShape") same_kind = std::holds_alternative<physics::Capsule>(shape) && check(std::get<physics::Capsule>(shape), radius);
                    else same_kind = std::holds_alternative<physics::Cylinder>(shape) && check(std::get<physics::Cylinder>(shape), kind == "ConeShape" ? 0.0 : radius);
                    // The shape's axis is its frame's Y.
                    const auto axis = w[4] == "X" ? std::array<double, 3>{1, 0, 0} : w[4] == "Y" ? std::array<double, 3>{0, 1, 0} :
                                                                                                   std::array<double, 3>{0, 0, 1};
                    const auto expected = convert(axis);
                    const auto actual = collider->Rotation ? numeric::Rotate(*collider->Rotation, numeric::vec3{0, 1, 0}) : numeric::vec3{0, 1, 0};
                    for (uint32_t i = 0; i < 3; ++i) same_kind = same_kind && Near(expected[i], actual[i]);
                } else if (kind == "PlaneShape") {
                    same_kind = std::holds_alternative<physics::Plane>(shape);
                } else if (kind == "MeshShape") {
                    const auto approximation = w[4];
                    if (approximation == "convexHull" || approximation == "convexDecomposition") same_kind = std::holds_alternative<physics::ConvexHull>(shape);
                    else if (approximation == "boundingCube") same_kind = std::holds_alternative<physics::Box>(shape);
                    else if (approximation == "boundingSphere") same_kind = std::holds_alternative<physics::Sphere>(shape);
                    else same_kind = std::holds_alternative<physics::TriangleMesh>(shape);
                }
                if (!same_kind) return fail("shape differs");
                if (body_path(collider->Node) != w[at("body") + 1u]) return fail("body differs");
                const auto material = w[at("materials") + 1u];
                if (material == "-" ? collider->Material.has_value() : !collider->Material) return fail("material presence differs");
                if (collider->Material) {
                    const auto &m = physics.Materials[*collider->Material];
                    const auto values = material_line(material);
                    if (m.Name != LastName(material) || values.size() < 10u || !Near(Num(values[4]), m.StaticFriction) || !Near(Num(values[6]), m.DynamicFriction) || !Near(Num(values[8]), m.Restitution)) return fail("material differs");
                }
                std::vector<std::string_view> groups;
                for (auto g = at("groups") + 1u; g < w.size() && w[g] != "-"; ++g) groups.push_back(group_name(w[g]));
                if (held) {
                    if (collider->Filter.has_value() == groups.empty()) return fail("collision filter presence differs");
                    if (collider->Filter && !std::ranges::contains(groups, physics.Filters[*collider->Filter].Name)) return fail("collision filter differs");
                    continue;
                }
                std::vector<std::string_view> systems;
                if (collider->Filter) {
                    for (const auto s : physics.Filters[*collider->Filter].Systems) systems.push_back(physics.Systems[s]);
                }
                std::ranges::sort(groups), std::ranges::sort(systems);
                if (groups != systems) return fail("collision groups differ");
            } else if (w[2] == "joint") {
                const auto joint = std::ranges::find(physics.Joints, path, &usd::PhysicsJointPrim::Path);
                const bool expected = w[at("enabled") + 1u] == "1" && (w[at("body0") + 1u] != "-" || w[at("body1") + 1u] != "-");
                if ((joint != physics.Joints.end()) != expected) return fail("joint presence differs");
                if (joint == physics.Joints.end()) continue;
                if (joint->EnableCollision != (w[at("collision") + 1u] == "1")) return fail("collision differs");
                // A break force carries mass, and a break torque a lever arm.
                const auto same_limit = [&](uint32_t k, double unit, std::optional<float> actual) {
                    const double value = Num(w[at("break") + k]);
                    return std::isfinite(value) ? actual && Near(value * unit, *actual) : !actual;
                };
                if (!same_limit(1, kilograms * scale, joint->BreakForce) || !same_limit(2, kilograms * scale * scale, joint->BreakTorque)) return fail("break limits differ");
                for (const int i : {0, 1}) {
                    const auto &frame = (i == 0) != joint->Swapped ? joint->Owner : joint->Connected;
                    const auto position = frame.Node == usd::NoIndex ? frame.Position : numeric::vec3{world(frame.Node) * numeric::vec4{frame.Position, 1.f}};
                    const auto p = unconvert(position);
                    const auto k = at(std::format("frame{}", i)) + 1u;
                    for (uint32_t c = 0; c < 3; ++c) {
                        if (!Near(Num(w[k + c]), p[c] / scale)) return fail(std::format("frame {} differs", i));
                    }
                    if (frame.Node != usd::NoIndex ? joint_body_path(frame.Node) != w[at(std::format("body{}", i)) + 1u] : w[at(std::format("body{}", i)) + 1u] != "-") return fail(std::format("body {} differs", i));
                }
                const auto kind = w[3];
                if (kind != "RevoluteJoint" && kind != "PrismaticJoint" && kind != "SphericalJoint") continue;
                const auto axis = uint8_t(w[at("axis") + 1u] == "Y" ? 1u : w[at("axis") + 1u] == "Z" ? 2u :
                                                                                                       0u);
                const bool limited = w[at("limit") + 1u] == "1";
                const double low = Num(w[at("limit") + 2u]), high = Num(w[at("limit") + 3u]);
                const float sign = joint->Swapped ? -1.f : 1.f;
                const auto &limits = joint->Description.Limits;
                const auto limit_of = [&](bool linear, std::vector<uint8_t> axes) {
                    return std::ranges::find_if(limits, [&](const PhysicsJointLimit &l) { return (linear ? l.LinearAxes : l.AngularAxes) == axes && !(l.Min == 0.f && l.Max == 0.f); });
                };
                if (kind == "SphericalJoint") {
                    if (!limited || low < 0 || high < 0) continue;
                    if (low == high) {
                        const auto l = limit_of(false, {uint8_t((axis + 1u) % 3u), uint8_t((axis + 2u) % 3u)});
                        if (l == limits.end() || !Near(low * std::numbers::pi / 180, l->Max.value_or(NAN))) return fail("cone limit differs");
                    } else {
                        const auto l0 = limit_of(false, {uint8_t((axis + 2u) % 3u)}), l1 = limit_of(false, {uint8_t((axis + 1u) % 3u)});
                        if (l0 == limits.end() || l1 == limits.end() || !Near(low * std::numbers::pi / 180, l0->Max.value_or(NAN)) || !Near(high * std::numbers::pi / 180, l1->Max.value_or(NAN))) return fail("elliptic cone limits differ");
                    }
                    continue;
                }
                const bool linear = kind == "PrismaticJoint";
                const double unit = linear ? scale : std::numbers::pi / 180;
                const auto l = limit_of(linear, {axis});
                if (limited && std::isfinite(low) && std::isfinite(high)) {
                    const double min = (joint->Swapped ? -high : low) * unit, max = (joint->Swapped ? -low : high) * unit;
                    if (l == limits.end() || !Near(min, l->Min.value_or(NAN)) || !Near(max, l->Max.value_or(NAN))) return fail("limit differs");
                }
                if (const auto d = at("drive"); d < w.size() && w[d + 1u] == "1") {
                    const auto drive = std::ranges::find(joint->Description.Drives, linear ? PhysicsDriveType::Linear : PhysicsDriveType::Angular, &PhysicsJointDrive::Type);
                    if (drive == joint->Description.Drives.end()) return fail("drive is missing");
                    const bool acceleration = w[d + 7u] == "1";
                    const double mass = acceleration ? 1.0 : kilograms, gain = linear || acceleration ? 1.0 : scale * scale * 180 / std::numbers::pi;
                    const double force_limit = Num(w[d + 4u]);
                    if (!Near(sign * Num(w[d + 2u]) * unit, drive->PositionTarget) || !Near(sign * Num(w[d + 3u]) * unit, drive->VelocityTarget)) return fail("drive target differs");
                    if (!Near(Num(w[d + 5u]) * mass * gain, drive->Stiffness) || !Near(Num(w[d + 6u]) * mass * gain, drive->Damping)) return fail("drive gains differ");
                    if (!Near(std::isfinite(force_limit) && force_limit < 3e38 ? force_limit * kilograms * (linear ? scale : scale * scale) : std::numeric_limits<float>::max(), drive->MaxForce)) return fail("drive force limit differs");
                }
            } else if (w[2] == "filtered") {
                filtered[path] = {w.begin() + 3, w.end()};
            } else if (w[2] == "articulation") {
                for (const auto body : std::span{w}.subspan(4)) {
                    if (const auto found = node_of.find(body); found != node_of.end()) pair_nodes[path].insert(found->second);
                }
            } else if (w[2] == "group") {
                const auto merge = w[w.size() - 1u];
                if (held ? !std::ranges::contains(physics.Filters, group_name(path), &usd::PhysicsFilter::Name) : !std::ranges::contains(physics.Systems, merge == "-" ? group_name(path) : merge)) return fail("collision system is missing");
            }
        }
    }
    std::map<uint32_t, std::set<uint32_t>> expected, read;
    for (const auto &[path, targets] : filtered) {
        for (const auto target : targets) {
            for (const auto owner : pair_nodes[path]) {
                for (const auto other : pair_nodes[target]) {
                    if (owner != other) expected[owner].insert(other);
                }
            }
        }
    }
    for (const auto &exclusion : physics.Exclusions) read[exclusion.Node].insert(exclusion.Nodes.begin(), exclusion.Nodes.end());
    if (read != expected) return "filtered pairs differ";
    return {};
}

// What the scene keeps of the prim at the path, if it keeps an entry for it.
const usd::KeptPrim *KeptOf(const usd::Scene &scene, std::string_view path) {
    for (const auto &node : scene.Nodes) {
        if (const auto found = node.Kept.Prims.find(std::string{path}); found != node.Kept.Prims.end()) return &found->second;
    }
    if (scene.DomeLight) {
        if (const auto found = scene.DomeLight->Kept.Prims.find(std::string{path}); found != scene.DomeLight->Kept.Prims.end()) return &found->second;
    }
    for (const auto &[kept_path, kept] : scene.Physics.Kept) {
        if (kept_path == path) return &kept;
    }
    for (const auto &joint : scene.Physics.Joints) {
        if (joint.Path == path) return &joint.Kept;
    }
    return nullptr;
}

// The first prim or authored property the scene neither maps, keeps nor reports, empty when there is none.
// A prim is mapped by a node or a kept entry of its path, by the material networks, by the gprims of its subsets and by the parents MeshEditor's attribute folds it into, and by holding nothing to keep as a scope or a prim of no type.
// A SkelAnimation or BlendShape prim is mapped when a skeleton or mesh binding reads it, and is otherwise reported by its type and path, which a read one never is.
// A prototype's prim that the load reads at its first instance's path is mapped at that path.
// It is reported by a problem naming its type or path, which leaves out its descendants with it.
// A property is mapped by the load's declared table `usd::Mapped`, whose complement the prim's kept entry holds, or reported by a problem naming it or its first namespace.
std::string CoverageDifference(const usd::Stage &stage, const usd::Scene &scene) {
    std::set<std::string, std::less<>> node_paths;
    for (const auto &node : scene.Nodes) node_paths.insert(node.Path);
    std::set<std::string> prototypes;
    const auto read = usd::BindingReads(scene.Animation);
    const auto reported = [&](std::string_view type, std::string_view path) {
        return std::ranges::any_of(scene.Problems, [&](const std::string &problem) { return (!type.empty() && problem.contains(type)) || problem.contains(path); });
    };
    std::string failure;
    // The prototype path and the instance path its prims read at, empty outside prototypes.
    using Proxy = std::pair<std::string, std::string>;
    const auto visit = [&](this const auto &self, usd::Prim prim, bool parent_mapped, const Proxy &proxy) -> void {
        if (!failure.empty() || !usd::IsActive(prim) || usd::SpecifierOf(prim) != UsdSpecifierDef) return;
        const auto path = usd::Path(prim);
        const auto read_path = proxy.first.empty() ? path : proxy.second + path.substr(proxy.first.size());
        const auto type = usd::TypeName(prim);
        const auto names = usd::PropertyNames(prim);
        const auto *kept = KeptOf(scene, path);
        if (!kept) kept = KeptOf(scene, read_path);
        const bool network = type == "Material" || type == "Shader" || type == "NodeGraph";
        const bool skeletal = type == "SkelAnimation" || type == "BlendShape";
        if (skeletal) {
            const bool was_read = read.contains(path) || read.contains(read_path);
            const bool left_out = reported("", std::format("{} {} ", type, path)) || reported("", std::format("{} {} ", type, read_path));
            if (was_read == left_out) {
                failure = std::format("the {} {} is {}", type, path, was_read ? "read and reported left out" : "neither read nor reported");
                return;
            }
            if (!was_read) return;
        }
        const auto part_of_parent = usd::AttributeOf(prim, usd::PartOfParentName);
        const bool folded = part_of_parent && usd::Get<bool>(*part_of_parent).value_or(false);
        const bool mapped = network || skeletal || node_paths.contains(path) || node_paths.contains(read_path) || kept || (parent_mapped && (type == "GeomSubset" || folded));
        if (!mapped) {
            if (reported(type, path)) return;
            if ((type.empty() || type == "Scope") && !usd::HoldsData(usd::Keep(prim, names))) {
                for (const auto child : usd::Children(prim)) self(child, false, proxy);
                return;
            }
            failure = std::format("the prim {} of type {} is neither mapped, kept nor reported", path, type);
            return;
        }
        if (!network) {
            for (const auto &name : names) {
                const auto attribute = usd::AttributeOf(prim, name);
                const auto relationship = attribute ? std::nullopt : usd::RelationshipOf(prim, name);
                const bool authored = attribute ? usd::IsAuthored(*attribute) : relationship && usd::IsAuthored(*relationship);
                if (!authored || usd::Mapped(prim, name) || (kept && kept->Properties.contains(name))) continue;
                const auto space = std::string_view{name}.substr(0, name.find(':'));
                if (reported("", std::format("{}.{}", path, name)) || (space.size() < name.size() && reported("", std::format("{} ", space)))) continue;
                failure = std::format("the property {}.{} is neither mapped nor kept", path, name);
                return;
            }
        }
        if (const auto prototype = usd::Prototype(prim)) {
            if (prototypes.insert(usd::Path(*prototype)).second) {
                for (const auto child : usd::Children(*prototype)) self(child, false, Proxy{usd::Path(*prototype), read_path});
            }
        }
        for (const auto child : usd::Children(prim)) self(child, true, proxy);
    };
    for (const auto child : usd::Children(usd::Root(stage))) visit(child, false, Proxy{});
    return failure;
}

// How the scene a stage reads into differs from the oracle's dump, empty when they agree.
// Each node outside prototypes is a prim of the dump, whose local transform it holds in MeshEditor's frame.
// A mesh's point, face and face vertex counts and its face vertex index hash match the dump, and its point hash too where the conversion is exact.
// A gprim's slot holds its bound material, its node's visibility is the prim's computed visibility, and each of its primvars is in the mesh or a reported problem.
// Each prototype is placed by a native instance or a point instancer.
std::string SceneDifference(std::string_view dump, const usd::Stage &stage) {
    auto scene = usd::ReadScene(stage);
    if (!scene) return {};
    std::vector<bool> placed(scene->Prototypes.size());
    for (const auto &node : scene->Nodes) {
        if (const auto *instance = std::get_if<usd::Instance>(&node.Content)) placed[instance->Prototype] = true;
        if (const auto *instancer = std::get_if<usd::PointInstancer>(&node.Content)) {
            for (const auto &points : instancer->Points) placed[points.Prototype] = true;
        }
    }
    if (const auto unplaced = std::ranges::find(placed, false); unplaced != placed.end()) return std::format("prototype {} is placed by nothing", scene->Prototypes[unplaced - placed.begin()].Path);
    const auto prims = DumpPrims(dump);
    const double scale = usd::MetersPerUnit(stage);
    const bool z_up = usd::UpAxis(stage) == "Z";
    // The point in USD's frame.
    const auto unconvert = [&](numeric::vec3 p) { return z_up ? std::array{p.x, -p.z, p.y} : std::array{p.x, p.y, p.z}; };
    std::vector<bool> hidden(scene->Nodes.size());
    for (uint32_t n = 0; n < scene->Nodes.size(); ++n) {
        const auto &node = scene->Nodes[n];
        hidden[n] = node.Invisible || (node.Parent != usd::NoIndex && hidden[node.Parent]);
        if (node.Prototype != usd::NoIndex) continue;
        const auto found = prims.find(DumpPath(prims, stage, node.Path));
        if (found == prims.end()) return std::format("node {} is no prim of the dump", node.Path);
        const auto &prim = found->second;
        const auto fail = [&](std::string_view what) { return std::format("{} {}", node.Path, what); };
        if (!prim.Xform.empty() && !prim.Reset) {
            if (auto difference = MatrixDifference(node.Transform, ParseMatrices(prim.Xform), z_up, scale); !difference.empty()) return fail("transform " + difference);
        }
        // A collider of a purpose the load leaves out loads hidden, and a skeleton loads whatever its purpose.
        const bool skeleton = std::holds_alternative<usd::Skeleton>(node.Content);
        const bool invisible = std::ranges::any_of(prim.Computed, [&](const std::string &line) { return line.starts_with("~ visibility invisible") || (!skeleton && (line.ends_with(" purpose guide") || line.ends_with(" purpose proxy"))); });
        if ((invisible || (node.Parent != usd::NoIndex && hidden[node.Parent])) != hidden[n]) return fail(std::format("is {} where the dump computes it {}", hidden[n] ? "hidden" : "shown", invisible ? "invisible" : "visible"));
        const auto bound = [&]() -> std::string {
            const auto line = std::ranges::find_if(prim.Computed, [](const std::string &l) { return l.starts_with("~ material full "); });
            if (line == prim.Computed.end()) return "<none>";
            const auto path = line->substr(16u);
            return path == "-" ? std::string{} : path;
        }();
        if (const auto *shape = std::get_if<usd::Shape>(&node.Content); shape && bound != "<none>") {
            const auto &material = usd::FullMaterialPath(shape->Slot);
            if (DumpPath(prims, stage, material) != bound) return fail(std::format("binds {} where the dump binds {}", material, bound));
        }
        if (std::holds_alternative<usd::Shape>(node.Content) && (prim.FirstSamples.contains("radiusTop") || prim.FirstSamples.contains("radiusBottom"))) {
            if (std::ranges::none_of(scene->Problems, [&](const std::string &problem) { return problem.contains(node.Path) && problem.contains("Time-varying shape"); })) return fail("loads sampled radii without reporting their default-time approximation");
        }
        // A point instancer places as many instances as the dump computes at the default time, and each transform the dump lists is a distinct instance's.
        // An instance's transform is its prototype root's, placed by the instance's position, rotation and scale.
        // OpenUSD composes a half orientation as if it were unit length, which holds the transform to 2e-3 of the unit orientation's.
        // The dump holds no transforms for an instancer whose arrays OpenUSD rejects.
        if (const auto *instancer = std::get_if<usd::PointInstancer>(&node.Content)) {
            std::vector<numeric::mat4> placed;
            for (const auto &points : instancer->Points) {
                const auto &prototype = scene->Prototypes[points.Prototype];
                const auto root = std::ranges::find(prototype.Roots, prototype.Path, [&](uint32_t r) { return scene->Nodes[r].Path; });
                const auto base = root == prototype.Roots.end() ? numeric::mat4{1.f} : scene->Nodes[*root].Transform;
                for (size_t i = 0; i < points.Positions.size(); ++i) {
                    const auto &q = points.Rotations[i];
                    placed.push_back(ToMatrix(Transform{.P = points.Positions[i], .R = numeric::quat{q.w, q.x, q.y, q.z}, .S = points.Scales[i]}) * base);
                }
            }
            const auto line = std::ranges::find_if(prim.Computed, [](const std::string &l) { return l.starts_with("~ instances default "); });
            const std::string_view text = line == prim.Computed.end() ? std::string_view{"[0]"} : std::string_view{*line}.substr(20u);
            if (text == "-") continue;
            if (const auto count = CountAndHash(text).first; count != placed.size()) return fail(std::format("places {} instances where the dump places {}", placed.size(), count));
            const auto listed = text.find(' ', text.find('#'));
            std::vector<bool> matched(placed.size());
            for (const auto element : listed == std::string_view::npos ? std::vector<std::string_view>{} : Split(text.substr(listed + 1u), '|')) {
                const auto words = element.substr(element.find_first_not_of(' '));
                if (words.starts_with("...")) continue;
                const auto matrices = ParseMatrices(words.substr(0, words.find_last_not_of(' ') + 1u));
                const auto indices = std::views::iota(size_t{0}, placed.size());
                const auto found = std::ranges::find_if(indices, [&](size_t k) { return !matched[k] && MatrixDifference(placed[k], matrices, z_up, scale, 2e-3).empty(); });
                if (found == indices.end()) return fail(std::format("places no instance at {}", words));
                matched[*found] = true;
            }
        }
        const auto *mesh_index = std::get_if<uint32_t>(&node.Content);
        if (!mesh_index) continue;
        const auto &mesh = scene->Meshes[*mesh_index];
        const auto &material = usd::FullMaterialPath(usd::MaterialSlotsOf(*scene, node).front());
        if (bound != "<none>" && DumpPath(prims, stage, material) != bound) return fail(std::format("binds {} where the dump binds {}", material, bound));
        // A mesh whose points are time-sampled reads its arrays at their first samples.
        const bool sampled = prim.FirstSamples.contains("points");
        const auto defaults = [&](std::string_view name) {
            if (const auto f = prim.FirstSamples.find(name); sampled && f != prim.FirstSamples.end()) return std::string_view{f->second};
            const auto f = prim.Defaults.find(name);
            return f == prim.Defaults.end() ? std::string_view{} : std::string_view{f->second};
        };
        const auto [point_count, point_hash] = CountAndHash(defaults("points"));
        if (point_count != mesh.Data.Positions.size()) return fail(std::format("has {} points where the dump has {}", mesh.Data.Positions.size(), point_count));
        if (scale == 1.0) {
            std::vector<float> points;
            for (const auto p : mesh.Data.Positions)
                for (const auto x : unconvert(p)) points.push_back(x + 0.f);
            if (Hash(std::as_bytes(std::span{points})) != point_hash) return fail("points hash otherwise than the dump's");
        }
        if (mesh.Kind == usd::MeshKind::Polygons) {
            const auto [face_count, _] = CountAndHash(defaults("faceVertexCounts"));
            const auto [index_count, index_hash] = CountAndHash(defaults("faceVertexIndices"));
            if (face_count != mesh.Data.FaceCount() || index_count != mesh.Data.FaceCorners.size()) return fail(std::format("has {} faces and {} corners where the dump has {} and {}", mesh.Data.FaceCount(), mesh.Data.FaceCorners.size(), face_count, index_count));
            const bool left_handed = defaults("orientation") == "\"leftHanded\"";
            std::vector<int32_t> indices;
            for (uint32_t f = 0; f < mesh.Data.FaceCount(); ++f) {
                const auto face = mesh.Data.Face(f);
                for (size_t k = 0; k < face.size(); ++k) indices.push_back(int32_t(face[left_handed ? face.size() - 1u - k : k]));
            }
            if (Hash(std::as_bytes(std::span{indices})) != index_hash) return fail("face vertex indices hash otherwise than the dump's");
        }
        for (const auto &line : prim.Computed) {
            if (!line.starts_with("~ primvar ")) continue;
            const auto name = line.substr(10u, line.find(' ', 10u) - 10u);
            if (name == "normals" || name == "displayColor" || name == "displayOpacity" || name.starts_with("skel:")) continue;
            const bool held = std::ranges::any_of(mesh.Attrs.Custom, [&](const CustomAttribute &a) { return std::string_view{a.Name.data()} == name; }) || std::ranges::contains(mesh.Texcoords, name, &usd::Texcoords::Name) || (name == "tangents" && mesh.Attrs.Tangents);
            const bool reported = std::ranges::any_of(scene->Problems, [&](const std::string &problem) { return problem.contains(node.Path) || problem.starts_with("Primvars of type"); });
            // A string or token primvar is kept on the prim that authors it.
            const auto owner = line.substr(line.rfind(' ') + 1u);
            const auto *kept = KeptOf(*scene, owner);
            const bool kept_primvar = kept && kept->Properties.contains("primvars:" + std::string{name});
            if (!held && !reported && !kept_primvar) return fail(std::format("leaves out the primvar {} unreported", name));
        }
    }
    if (auto difference = PhysicsDifference(prims, *scene, stage); !difference.empty()) return "physics " + difference;
    if (auto difference = CoverageDifference(stage, *scene); !difference.empty()) return difference;
    return AnimationDifference(dump, stage, *scene, [&](const std::string &path) { return DumpPath(prims, stage, path); });
}

// How a stage's reads differ from its oracle dump, empty when they read alike.
std::string ReadFailure(const Entry &entry) {
    if (entry.Status.empty()) return "has no dump";
    if (entry.Status != "ok" && entry.Status != "unopened") return {};
    const auto path = SourceDir / entry.Path;
    const auto stage = usd::Open(path);
    const bool opens = entry.Status == "ok";
    if (stage.has_value() != opens) return opens ? "does not open" : "opens";
    if (!stage || std::ranges::any_of(VersionSkippedStages, [&](std::string_view prefix) { return entry.Path.starts_with(prefix); })) return {};
    const auto expected = File::ReadAsString(OracleDir / (entry.Path + ".ok")).value_or("");
    const auto actual = Dumper{.RootDir = std::filesystem::absolute(path).parent_path().lexically_normal()}.Dump(*stage);
    const bool materialx = entry.Path.ends_with(".mtlx");
    if (auto difference = FirstDifference(Comparable(WithoutComputed(expected), materialx), Comparable(WithoutComputed(actual), materialx), SameRead); !difference.empty()) return difference;
    const auto same_schema = [](std::string_view x, std::string_view y) { return SameNumbers(x, y, 1e-6, 1.0, true); };
    if (auto difference = FirstDifference(SchemaLines(expected), SchemaLines(actual), same_schema); !difference.empty()) return "schema" + difference;
    if (auto difference = SceneDifference(expected, *stage); !difference.empty()) return "scene " + difference;
    return FirstDifference(ReadShading(expected), StageShading(*stage), std::ranges::equal_to{});
}

// Reads stages until none are left, and writes each stage's failure to the file `dir/<task>`.
// The file `dir/tasks` holds the counter of the next task, which workers share through a mapping, followed by the manifest index of each stage in task order.
[[noreturn]] void RunWorker(const std::filesystem::path &dir) {
    const auto manifest = Manifest();
    // A worker that cannot map the tasks exits with a failure status.
    const auto file = open((dir / "tasks").c_str(), O_RDWR);
    if (file < 0) std::_Exit(1);
    auto *mapped = mmap(nullptr, (manifest.size() + 1) * sizeof(uint32_t), PROT_READ | PROT_WRITE, MAP_SHARED, file, 0);
    close(file);
    if (mapped == MAP_FAILED) std::_Exit(1);
    auto *tasks = static_cast<uint32_t *>(mapped);
    for (uint32_t i; (i = std::atomic_ref{tasks[0]}.fetch_add(1)) < manifest.size();) {
        const auto failure = ReadFailure(manifest[tasks[1 + i]]);
        (void)File::WriteAtomic(dir / std::to_string(i), std::as_bytes(std::span{failure}));
    }
    // Exiting skips the suites, which the test runner otherwise runs at exit.
    std::_Exit(0);
}
} // namespace

// Runs the suites, filtered by the test name pattern given as the first argument, or with `--usd-worker <dir>` the tasks of one worker process.
int main(int argc, const char **argv) {
    if (argc > 1) {
        const std::string_view first{argv[1]};
        if (argc == 3 && first == "--usd-worker") RunWorker(argv[2]);
        boost::ut::cfg<boost::ut::override> = {.filter = first};
    }
    return RunSuites();
}

suite<"UsdStage"> usd_stage_tests = [] {
    "A failed crate encode preserves the destination"_test = [] {
        const TestDir dir{"UsdCrateFailure"};
        std::filesystem::create_directories(dir.Path);
        usd::Layer layer;
        usd::DefinePrim(layer, "/First", "Xform");
        for (const auto extension : {".usdc", ".usdz"}) {
            const auto path = dir.Path / std::format("scene{}", extension);
            expect(fatal(usd::Export(layer, path)));
            const auto before = File::ReadAsString(path);
            expect(fatal(before.has_value()));
            RejectCompression = true;
            const bool saved = usd::Export(layer, path);
            RejectCompression = false;
            expect(!saved);
            expect(File::ReadAsString(path) == before);
        }
    };
    "Reads equal the oracle dump"_test = [] {
        const TestDir dir{"UsdStageTest"};
        std::filesystem::create_directories(dir.Path);
        const auto manifest = Manifest();
        // Stages run in order of their estimated cost, so that the longest tasks start first.
        std::vector<std::pair<size_t, uint32_t>> costs(manifest.size());
        ParallelFor(uint32_t(manifest.size()), [&](uint32_t i) { costs[i] = {ReadCost(manifest[i]), i}; });
        std::ranges::sort(costs, std::greater{});
        std::vector<uint32_t> tasks{0};
        for (const auto &[cost, i] : costs) tasks.push_back(i);
        expect(File::WriteAtomic(dir.Path / "tasks", std::as_bytes(std::span{tasks})).has_value());
        // Stages run in worker processes, since OpenUSD's notice registry crashes when stages close on several threads at once.
        std::array<char, PATH_MAX> executable;
        uint32_t executable_size{executable.size()};
        _NSGetExecutablePath(executable.data(), &executable_size);
        const std::array<const char *, 4> argv{executable.data(), "--usd-worker", dir.Path.c_str(), nullptr};
        std::vector<pid_t> workers(std::thread::hardware_concurrency());
        for (auto &pid : workers) expect(posix_spawn(&pid, executable.data(), nullptr, nullptr, const_cast<char *const *>(argv.data()), *_NSGetEnviron()) == 0);
        for (const auto pid : workers) {
            int status;
            waitpid(pid, &status, 0);
            expect(WIFEXITED(status) && WEXITSTATUS(status) == 0) << "worker exit status" << status;
        }
        for (uint32_t i = 0; i < manifest.size(); ++i) {
            const auto failure = File::ReadAsString(dir.Path / std::to_string(i)).value_or("not run");
            expect(failure.empty()) << std::format("{} {}", manifest[tasks[1 + i]].Path, failure);
        }
    };
};
