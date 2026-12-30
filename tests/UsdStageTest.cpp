#include "File.h"
#include "Parallel.h"
#include "Paths.h"
#include "RunSuites.h"
#include "TestPaths.h"
#include "TransformMath.h"
#include "animation/Evaluate.h"
#include "armature/Armature.h"
#include "armature/ArmatureComponents.h"
#include "gpu/SphericalHarmonics.h"
#include "usd/Layer.h"
#include "usd/Package.h"
#include "usd/Scene.h"
#include "usd/ShapeFields.h"

#include <CommonCrypto/CommonDigest.h>
#include <compression.h>
#include <crt_externs.h>
#include <dlfcn.h>
#include <mach-o/dyld.h>
#include <spawn.h>
#include <sys/mman.h>

#include <charconv>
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
// The build writes one <path>.<status> file per corpus stage.
const std::filesystem::path OracleDir{MESHEDITOR_USD_ORACLE_DIR};

// Compare authored samples in the dump and also evaluate spline transforms at each display frame.
std::set<double> TransformTimes(usd::Prim prim, const usd::StageTime *range = nullptr) {
    std::set<double> times;
    const auto ops = usd::GetArray<usd::Token>(prim, "xformOpOrder");
    if (!ops) return times;
    for (const auto &op : usd::EffectiveOrder(*ops)) {
        const auto attr = usd::AttributeOf(prim, usd::OpProperty(op));
        if (!attr) continue;
        times.insert_range(usd::TimeSamples(*attr));
        if (range && usd::HasSpline(*attr)) {
            const auto step = range->TimeCodesPerSecond / range->FramesPerSecond;
            for (double t = range->Start; t < range->End - step * 1e-6; t += step) times.insert(t);
            times.insert(range->End);
        }
    }
    return times;
}

// Skip metadata printed separately or represented by composition results.
constexpr std::string_view PrimFields[]{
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
constexpr std::string_view PropertyFields[]{"typeName", "custom", "variability", "default", "timeSamples", "connectionPaths", "targetPaths", "spline"};
// Print only the ends of arrays longer than FullCount.
constexpr size_t FullCount{16}, EndCount{3};
// Summarize longer sequences by count, hash and endpoint samples.
constexpr size_t FullSamples{4};

// Normalize signed zero because crate drops the sign for integral values.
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

std::string Hash(std::span<const std::byte> bytes) {
    std::array<uint8_t, CC_SHA256_DIGEST_LENGTH> digest;
    CC_SHA256(bytes.data(), CC_LONG(bytes.size()), digest.data());
    std::string hex;
    for (size_t i = 0; i < 8; ++i) hex += std::format("{:02x}", digest[i]);
    return hex;
}

template<typename T> T Load(const std::byte *data) {
    T value;
    std::memcpy(&value, data, sizeof(T));
    return value;
}

// Match the canonical text format of script/UsdOracle.py.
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
        if (const auto size = usd::ElementSize(value.Type)) return value.Bytes.size() / size;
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
            default: return usd::WithComponent(value.Type, [&]<typename T>() {
                const size_t n = usd::ElementSize(value.Type) / sizeof(T);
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

    std::string ArrayHash(const usd::Value &value) const {
        if (value.Texts.empty() || value.Type == UsdStorageTimeCode) {
            auto bytes = value.Bytes;
            usd::WithComponent(value.Type, [&]<typename T>() {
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

    std::string Loose(const usd::Value &value) const {
        if (value.Type == UsdStorageUnsupported) return "?";
        if (!value.IsArray) return Element(value, 0);
        const auto count = Count(value);
        std::string text = std::format("[{}]", count);
        for (size_t i = 0; i < count; ++i) (text += i == 0 ? " " : " | ") += Element(value, i);
        return text;
    }

    void Metadata(std::string_view indent, const auto &object, const auto &excluded) {
        for (const auto &[key, value] : usd::AuthoredMetadata(object, excluded)) {
            if (value.Type == UsdStorageUnsupported) {
                Line(std::format("{}meta {} = ?", indent, key));
            } else if (value.Type == UsdStorageDictionary) {
                if (value.Entries.empty()) Line(std::format("{}meta {} = {{}}", indent, key));
                for (const auto &[path, entry] : value.Entries) Line(std::format("{}meta {}:{} = {}", indent, key, path, Loose(entry)));
            } else {
                Line(std::format("{}meta {} = {}", indent, key, Loose(value)));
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

    void ComputedLines(usd::Prim prim) {
        if (usd::IsSchema(prim, "Gprim") || usd::IsSchema(prim, "GeomSubset")) {
            const auto bound = usd::BoundMaterial(prim, usd::MaterialPurpose::Full);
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
            std::vector<std::string> samples;
            for (const auto time : TransformTimes(prim)) samples.push_back(std::format("{} {}", Number(time), Matrix(*usd::LocalTransform(prim, time))));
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

std::string WithoutComputed(std::string_view text) {
    std::string out;
    for (const auto view : Split(text, '\n')) {
        if (view.empty() || view.starts_with('~')) continue;
        // The MaterialX reference build predates these three UsdMedia schema properties.
        if (view.starts_with("  attr authorship:") && view.ends_with("authored=0") &&
            (view.contains(":contact ") || view.contains(":copyrightOwner ") || view.contains(":instanceID "))) continue;
        (out += view) += '\n';
    }
    return out;
}

// Append computed fields after each prim.
std::vector<std::string> SchemaLines(std::string_view dump) {
    constexpr std::array Computed{"~ material ", "~ primvar ", "~ skeleton ", "~ skinned "};
    std::vector<std::string> lines;
    std::string_view prim, attribute;
    // Unreadable primvars can be blocked or have an unexpected type.
    std::vector<std::string_view> unread;
    for (const auto line : Split(dump, '\n')) {
        if (line.starts_with("prim ")) {
            prim = line;
            unread.clear();
        } else if (line.starts_with("  attr primvars:")) {
            attribute = line.substr(16, line.find(' ', 16u) - 16u);
            if (line.contains("authored=1")) unread.push_back(attribute);
        } else if (line.starts_with("    default = ") || line.starts_with("    sample")) {
            std::erase(unread, attribute);
        } else if (line.starts_with("~ primvar ") && std::ranges::contains(unread, line.substr(10, line.find(' ', 10u) - 10u))) {
            continue;
        } else if (std::ranges::any_of(Computed, [&](std::string_view prefix) { return line.starts_with(prefix); })) {
            lines.push_back(std::format("{}\n  {}", prim, line));
        }
    }
    return lines;
}
// Scale numeric tolerance by the larger magnitude or floor, whichever is greater.
// Enable hashes to accept any pair of array hashes.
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
std::string FirstDifference(const auto &expected, const auto &actual, auto &&same) {
    const auto [at_expected, at_actual] = std::ranges::mismatch(expected, actual, same);
    if (at_expected == expected.end() && at_actual == actual.end()) return {};
    return std::format("\n  {}\n  {}", at_expected == expected.end() ? "<end>" : *at_expected, at_actual == actual.end() ? "<end>" : *at_actual);
}

// Sort material surfaces and shader input sources outside prototypes.
std::vector<std::string> ReadShading(std::string_view dump) {
    std::vector<std::string> lines;
    for (const auto view : Split(dump, '\n')) {
        if ((!view.starts_with("~ surface ") && !view.starts_with("~ source ")) || view.contains("<proto#")) continue;
        // Use the first source of a multi-source input.
        const auto first = view.find(' ', view.find(' ', 10u) + 1u);
        lines.emplace_back(view.substr(0, first));
    }
    std::ranges::sort(lines);
    return lines;
}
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

// Compare dumps for ok and require an open failure for unopened.
// Skip aggregate scenes. Exercise the importer even if the reference process crashed.
struct Entry {
    std::string Path, Status;
};

std::vector<Entry> Manifest() {
    std::vector<Entry> entries;
    for (const auto *corpus : {"tests/fixtures/usd", "external/usd-assets", "external/usd-museum"}) {
        for (const auto &file : std::filesystem::recursive_directory_iterator{SourceDir / corpus}) {
            if (const auto extension = file.path().extension().string(); (!std::ranges::contains(usd::StageExtensions, extension) && extension != ".mtlx") || extension == ".vdb") continue;
            auto &entry = entries.emplace_back(file.path().lexically_relative(SourceDir).string());
            for (const auto *status : {"ok", "unopened", "error", "crash", "excluded"}) {
                if (std::filesystem::exists(OracleDir / std::format("{}.{}", entry.Path, status))) entry.Status = status;
            }
        }
    }
    std::ranges::sort(entries, {}, &Entry::Path);
    return entries;
}

// Allow rounding in time-varying lines because OpenUSD versions apply layer offsets differently.
bool SameRead(std::string_view expected, std::string_view actual) {
    if (expected == actual) return true;
    const auto timed = [](std::string_view line) {
        const auto text = line.substr(line.find_first_not_of(' '));
        return text.starts_with("xform ") || text.starts_with("sample ");
    };
    return timed(expected) && timed(actual) && SameNumbers(expected, actual, 1e-12, 0.0, false);
}

// Estimate read cost from dump size plus array element counts.
size_t ReadCost(const Entry &entry) {
    if (entry.Status != "ok") return 0;
    const auto dump = WithoutComputed(File::ReadAsString(OracleDir / (entry.Path + ".ok")).value_or(""));
    size_t cost{dump.size()}, samples{1};
    for (const auto line : Split(dump, '\n')) {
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
// Map instance descendants to prototype prim paths using the dump's prototype label from an instance outside prototypes.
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
std::pair<size_t, std::string_view> CountAndHash(std::string_view text) {
    if (!text.starts_with('[')) return {0u, {}};
    size_t count = 0;
    std::from_chars(text.data() + 1, text.data() + text.size(), count);
    const auto hash = text.find('#');
    return {count, hash == std::string_view::npos ? std::string_view{} : text.substr(hash + 1u, 16u)};
}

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
// Compare after frame conversion C M C⁻¹ with C = s A, interpreting row-vector rows as columns.
// Scale tolerance per element by the larger of one and its magnitude.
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
// Compare joint order, bind and rest transforms, sampled joint poses and node transforms in the converted frame.
// Expand constant influences per point and remap skin indices into skeleton order before hashing.
// Require normalized influences in source order or a path-specific diagnostic for each skinned mesh.
std::string AnimationDifference(std::string_view dump, const usd::Stage &stage, const usd::Scene &scene, auto &&dump_path) {
    const bool z_up = usd::UpAxis(stage) == "Z";
    const double scale = usd::MetersPerUnit(stage);
    std::map<std::string, std::vector<std::pair<std::string, std::string>>, std::less<>> poses;
    std::map<std::string, std::string, std::less<>> joints, influences, methods;
    for (const auto line : Split(dump, '\n')) {
        if (line.starts_with("~ pose ")) {
            const auto rest = line.substr(7u);
            const auto path_end = rest.find(' '), label_end = rest.find(' ', path_end + 1u);
            poses[std::string{rest.substr(0, path_end)}].emplace_back(rest.substr(path_end + 1u, label_end - path_end - 1u), rest.substr(label_end + 1u));
        } else if (line.starts_with("~ skeleton ") && line.contains(" joints ")) {
            const auto rest = line.substr(11u);
            joints.emplace(rest.substr(0, rest.find(' ')), rest.substr(rest.find(" joints ") + 8u));
        } else if (line.starts_with("~ deformation ")) {
            const auto rest = line.substr(14u);
            const auto split = rest.find(" method ");
            methods.emplace(rest.substr(0, split), rest.substr(split + 8, rest.find(" shapes ") - split - 8));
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
    // The oracle omits skeletons without bound meshes.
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
        for (const auto &[label, text] : pose->second) {
            const auto matrices = ParseMatrices(text);
            if (matrices.size() != skeleton.Joints.size()) return fail(std::format("{} holds {} matrices for {} joints", label, matrices.size(), skeleton.Joints.size()));
            double time{0};
            std::from_chars(label.data(), label.data() + label.size(), time);
            for (uint32_t j = 0; j < skeleton.Joints.size(); ++j) {
                auto actual = label == "bind" ? usd::ToMat4(skeleton.Bind[j]) : ToMatrix(skeleton.Rest[j]);
                if (label != "bind" && label != "rest" && !skeleton.Tracks.empty()) {
                    BoneDelta delta;
                    for (const auto &ch : skeleton.Tracks[j]) animation::ApplyChannel(delta, ch, animation.Time.Seconds(time));
                    actual = ToMatrix(ComposeWithDelta(skeleton.Rest[j], delta.Value));
                }
                if (auto difference = MatrixDifference(actual, std::span{matrices}.subspan(j, 1), z_up, scale); !difference.empty()) return fail(std::format("{} joint {} {}", label, skeleton.Joints[j], difference));
            }
        }
    }
    std::vector<usd::SkeletonBinding> bindings;
    for (const auto prim : usd::Children(usd::Root(stage))) bindings.append_range(usd::SkeletonBindings(std::array{prim}));
    std::set<std::string_view> skinned;
    for (const auto &skin : animation.Skins) {
        const auto &node = scene.Nodes[skin.Node];
        const auto &path = node.GprimPath.empty() ? node.Path : node.GprimPath;
        if (const auto method = find(methods, path); method != methods.end() && skin.DualQuaternion != (method->second == "dualQuaternion")) return std::format("skin {} should use {}", path, method->second);
        const auto found = find(influences, path);
        if (found == influences.end()) return std::format("skin {} is no skin of the dump", path);
        skinned.insert(found->first);
        const usd::SkeletonBinding *binding = nullptr;
        const usd::SkinTarget *target = nullptr;
        for (const auto &b : bindings) {
            if (const auto t = std::ranges::find(b.Targets, path, &usd::SkinTarget::Path); t != b.Targets.end()) std::tie(binding, target) = std::pair{&b, &*t};
        }
        if (!target) return std::format("skin {} is no skinned prim of the stage", path);
        const auto &primvars = target->SkinPrimvars;
        const auto indices = std::ranges::find(primvars, std::string_view{"skel:jointIndices"}, &usd::Primvar::Name), weights = std::ranges::find(primvars, std::string_view{"skel:jointWeights"}, &usd::Primvar::Name);
        if (indices == primvars.end() || weights == primvars.end()) return std::format("skin {} lacks joint indices or weights", path);
        const auto index_array = usd::GetArray<int32_t>(indices->Value);
        const auto weight_array = usd::GetArray<float>(weights->Value);
        if (!index_array || !weight_array) return std::format("skin {} holds joint indices or weights of another type than int and float arrays", path);
        const auto n = std::max(indices->ElementSize, 1u);
        const bool constant = indices->Interpolation == "constant";
        const auto joint_count = uint32_t(target->Joints ? target->Joints->size() : binding->Joints.size());
        const auto &deform = animation.Skins[scene.Meshes[skin.Mesh].Skin].Deform;
        const auto groups = deform.Groups;
        const auto points = scene.Meshes[skin.Mesh].Data.Positions.size();
        const auto count = constant ? groups : points * groups;
        if (skin.Joints != target->JointMap) return std::format("skin {} holds joints other than its skeleton joints", path);
        if (groups != (n + 3u) / 4u || deform.Joints.size() != count || deform.Weights.size() != count) return std::format("skin {} holds {} influences for {} points", path, deform.Joints.size(), points);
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
            if (!std::ranges::equal(held_joints, std::span{deform.Joints}.subspan(constant ? 0u : p * groups, groups)) || !std::ranges::equal(held_weights, std::span{deform.Weights}.subspan(constant ? 0u : p * groups, groups))) return std::format("skin {} point {} holds influences other than its own", path, p);
        }
        const auto actual = std::format("{} {} {}", n, Hash(std::as_bytes(std::span{joints})), Hash(std::as_bytes(std::span{joint_weights})));
        if (actual != found->second) return std::format("skin {} influences read {} where the dump gives {}", path, actual, found->second);
    }
    for (const auto &[path, _] : influences) {
        const auto prim = path.starts_with('<') ? std::nullopt : usd::PrimAt(stage, path);
        if (skinned.contains(path) || !prim || usd::TypeName(*prim) != "Mesh") continue;
        if (!std::ranges::any_of(scene.Problems, [&](const std::string &problem) { return problem.contains(path); })) return std::format("skinned mesh {} of the dump is neither skinned nor reported", path);
    }
    for (uint32_t n = 0; n < scene.Nodes.size(); ++n) {
        const auto &node = scene.Nodes[n];
        const auto *mesh = std::get_if<uint32_t>(&node.Content);
        const auto prim = usd::PrimAt(stage, node.Path);
        if (!prim || (mesh && scene.Meshes[*mesh].Skin != usd::NoIndex)) continue;
        const auto &rest = node.Local.Base;
        const auto times = TransformTimes(*prim, &animation.Time);
        for (auto i = times.begin(); i != times.end(); ++i) {
            const auto t = *i;
            if (auto next = std::next(i); next != times.end() && animation.Time.Seconds(*next) == animation.Time.Seconds(t)) continue;
            const auto local = usd::LocalTransform(*prim, t);
            if (!local) continue;
            const auto expected = std::bit_cast<std::array<double, 16>>(local->Rows);
            const auto seconds = animation.Time.Seconds(t);
            const auto native = animation::EvaluatePose(&rest, node.Tracks, seconds).value_or(rest);
            const auto evaluated = node.Local.Stack ? EvaluateStack(*node.Local.Stack, node.Tracks, seconds).Value * ToAffine(native) : ToAffine(native);
            if (auto difference = MatrixDifference(ToMatrix(evaluated), std::span{&expected, 1}, z_up, scale); !difference.empty()) return std::format("{} transform at {} {}", node.Path, t, difference);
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

// Compare UsdPhysics positions in stage units and space, limits and drive targets in the body0 owner frame and shape sizes before scaling.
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
    // Resolve each frame node to its body or use the node as a static collider.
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
    const auto group_name = [&](std::string_view group) -> std::string_view {
        const auto found = prims.find(group);
        return found == prims.end() || found->second.DisplayName.empty() ? LastName(group) : std::string_view{found->second.DisplayName};
    };
    // Match each collider's filter to a named group in the MeshEditor collision system.
    const bool held = std::ranges::any_of(prims, [](const auto &entry) { return entry.second.Defaults.contains("mesheditor:collisionSystems"); });
    bool scene_seen{false};
    // Expand filtered articulation pairs to body nodes and use the imported node for each body or collider.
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
                    // Convert world-scaled half extents to node-local box size.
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
                for (const auto &filter : physics.Filters) {
                    const auto definition = scene.Collections.find(filter.GroupPath + ".collection:colliders");
                    if (definition == scene.Collections.end()) return fail("collision group has no collection");
                    const auto group = usd::PrimAt(stage, filter.GroupPath);
                    if (!group || usd::CollectionsOf(*group).at(definition->first) != definition->second) return fail("group rules differ");
                    if (usd::Includes(usd::MembershipOf(*group, "colliders"), path)) systems.push_back(filter.Name);
                }
                std::ranges::sort(groups), std::ranges::sort(systems);
                if (groups != systems) return fail("collision groups differ");
            } else if (w[2] == "joint") {
                const auto joint = std::ranges::find(physics.Joints, path, &usd::PhysicsJointPrim::Path);
                const bool expected = w[at("enabled") + 1u] == "1" && (w[at("body0") + 1u] != "-" || w[at("body1") + 1u] != "-");
                if ((joint != physics.Joints.end()) != expected) return fail("joint presence differs");
                if (joint == physics.Joints.end()) continue;
                if (joint->EnableCollision != (w[at("collision") + 1u] == "1")) return fail("collision differs");
                // Scale break force by mass and break torque by the additional lever arm.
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

const usd::KeptPrim *KeptOf(const usd::Scene &scene, std::string_view path) {
    if (auto it = scene.Outputs.find(std::string{path}); it != scene.Outputs.end()) return &it->second;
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

// Report the first unmapped prim or property without preservation or a diagnostic.
// Include material networks, subsets, merged children and first-instance prototype paths in coverage and allow empty scopes and untyped prims.
// Require a binding or type and path diagnostic for SkelAnimation and BlendShape prims.
// Diagnostics by type or path cover descendants and properties require usd::Mapped, preservation or a name or namespace diagnostic.
std::string CoverageDifference(const usd::Stage &stage, const usd::Scene &scene) {
    std::set<std::string, std::less<>> node_paths;
    for (const auto &node : scene.Nodes) node_paths.insert(node.Path);
    std::set<std::string> prototypes;
    const auto read = usd::BindingReads(scene.Animation);
    const auto reported = [&](std::string_view type, std::string_view path) {
        return std::ranges::any_of(scene.Problems, [&](const std::string &problem) { return (!type.empty() && problem.contains(type)) || problem.contains(path); });
    };
    // Volumes keep the data of the prims they read below their own path.
    std::map<std::string, std::string, std::less<>> fields;
    for (const auto &node : scene.Nodes) {
        const auto *mesh = std::get_if<uint32_t>(&node.Content);
        const auto volume = mesh && !scene.Meshes[*mesh].Fields.empty() ? usd::PrimAt(stage, node.Path) : std::nullopt;
        if (!volume) continue;
        for (const auto &field : scene.Meshes[*mesh].Fields) fields.emplace(usd::Targets(*usd::RelationshipOf(*volume, "field:" + field.Name)).front(), std::format("{}/{}", node.Path, usd::PrimName(field.Name)));
    }
    std::string failure;
    // Map prototype paths to the first instance path.
    using Proxy = std::pair<std::string, std::string>;
    const auto visit = [&](this const auto &self, usd::Prim prim, bool parent_mapped, const Proxy &proxy) -> void {
        if (!failure.empty() || !usd::IsActive(prim) || usd::SpecifierOf(prim) != UsdSpecifierDef) return;
        const auto path = usd::Path(prim);
        const auto read_path = proxy.first.empty() ? path : proxy.second + path.substr(proxy.first.size());
        const auto type = usd::TypeName(prim);
        const auto names = usd::PropertyNames(prim);
        const auto *kept = KeptOf(scene, path);
        if (!kept) kept = KeptOf(scene, read_path);
        const auto field = fields.find(read_path);
        if (!kept && field != fields.end()) kept = KeptOf(scene, field->second);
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
        const bool mapped = network || skeletal || node_paths.contains(path) || node_paths.contains(read_path) || field != fields.end() || kept || (parent_mapped && (type == "GeomSubset" || folded));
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
                if (name.starts_with("collection:")) {
                    const auto split = name.rfind(':');
                    const auto key = path + "." + name.substr(0, split);
                    const auto field = name.substr(split + 1);
                    if (auto at = scene.Collections.find(key); at != scene.Collections.end()) {
                        const auto &data = at->second;
                        if (relationship && field == "includes" && usd::Targets(*relationship) == data.Includes) continue;
                        if (relationship && field == "excludes" && usd::Targets(*relationship) == data.Excludes) continue;
                        if (attribute && (field == "mode" || field == "expansionRule" || field == "includeRoot" || field == "membershipExpression")) {
                            const auto authored = usd::CollectionsOf(prim);
                            if (authored.contains(key) && authored.at(key) == data) continue;
                        }
                    }
                }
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

// Whether converted splats keep their places, their reach and their colors in every direction.
bool SameSplats(const SplatSource &stage, const SplatSource &converted, const usd::Conversion &conversion) {
    using namespace numeric;
    const auto reach = [](const SplatSource &splats, uint32_t i, vec3 d) {
        return Length(Rotate(Conjugate(UnitRotation(splats.Rotation ? splats.Rotation(i) : quat{})), d) * (splats.Scale ? splats.Scale(i) : vec3{1}));
    };
    const auto color = [](const SplatSource &splats, uint32_t i, vec3 d) {
        std::array<vec3, MaxHarmonics> harmonics{};
        if (splats.Harmonics) splats.Harmonics(i, std::span{harmonics}.first(splats.HarmonicCount));
        const auto weights = HarmonicsAt(d.x, d.y, d.z);
        vec3 sum{};
        for (uint32_t k = 0; k < MaxHarmonics; ++k) sum += harmonics[k] * weights[k];
        return sum;
    };
    for (uint32_t i = 0; i < stage.Count; ++i) {
        const auto p = stage.Position(i);
        if (converted.Position(i) != conversion.Point({p.x, p.y, p.z})) return false;
        for (const auto direction : {vec3{1, 2, 3}, vec3{-3, 1, 2}, vec3{2, -3, 1}, vec3{-1, -1, -4}, vec3{0, 1, 0}}) {
            const auto d = Normalize(direction), turned = conversion.Direction({d.x, d.y, d.z});
            if (std::abs(reach(stage, i, d) * conversion.Scale - reach(converted, i, turned)) > 1e-6) return false;
            if (Length(color(stage, i, d) - color(converted, i, turned)) > 1e-5) return false;
        }
    }
    return true;
}

// Compare local transforms, mesh counts and index hashes with the dump, including point hashes for exact conversions.
// Check material bindings and computed visibility and require imported primvars or diagnostics.
// Account for every prototype through native or point instances.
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
    const auto unconvert = [&](numeric::vec3 p) { return z_up ? std::array{p.x, -p.z, p.y} : std::array{p.x, p.y, p.z}; };
    std::vector<bool> hidden(scene->Nodes.size());
    for (uint32_t n = 0; n < scene->Nodes.size(); ++n) {
        const auto &node = scene->Nodes[n];
        hidden[n] = node.Visible == false || (node.Parent != usd::NoIndex && hidden[node.Parent]);
        if (node.Prototype != usd::NoIndex) continue;
        const auto found = prims.find(DumpPath(prims, stage, node.Path));
        if (found == prims.end()) return std::format("node {} is no prim of the dump", node.Path);
        const auto &prim = found->second;
        const auto fail = [&](std::string_view what) { return std::format("{} {}", node.Path, what); };
        for (std::string_view line : prim.Computed) {
            if (!line.starts_with("~ geom ")) continue;
            double t{};
            const auto [end, error] = std::from_chars(line.data() + 7, line.data() + line.size(), t);
            if (error != std::errc{} || end == line.data() + line.size()) return fail("invalid reference pose");
            const std::string_view data{end + 1, line.data() + line.size()};
            if (std::holds_alternative<usd::PointInstancer>(node.Content)) {
                const auto sample = usd::SampleInstances(stage, node.Path, t, true);
                const auto matrices = ParseMatrices(data);
                if (!sample || matrices.size() != sample->Placements.size()) return fail("wrong placement count");
                for (size_t i = 0; i < matrices.size(); ++i) {
                    const auto matrix = ToMatrix(sample->Placements[i].Pose);
                    if (auto diff = MatrixDifference(matrix, std::span{&matrices[i], 1}, z_up, scale); !diff.empty()) return fail(std::format("placement {} at {} {}", i, t, diff));
                }
            } else {
                const auto sample = usd::SampleMesh(stage, node.Path, t, true);
                if (!sample) return fail(sample.error());
                std::vector<float> points;
                for (const auto p : sample->Data.Positions)
                    for (const auto x : unconvert(p)) points.push_back(x + 0.f);
                if (Hash(std::as_bytes(std::span{points})) != CountAndHash(data).second) return fail(std::format("points differ at {}", t));
            }
        }
        if (!prim.Xform.empty() && !prim.Reset) {
            if (auto difference = MatrixDifference(node.Transform, ParseMatrices(prim.Xform), z_up, scale); !difference.empty()) return fail("transform " + difference);
        }
        // Preserve skeletons regardless of purpose and hide colliders with excluded purposes.
        const bool skeleton = std::holds_alternative<usd::Skeleton>(node.Content);
        const bool invisible = std::ranges::any_of(prim.Computed, [&](const std::string &line) { return line.starts_with("~ visibility invisible") || (!skeleton && (line.ends_with(" purpose guide") || line.ends_with(" purpose proxy"))); });
        if ((invisible || (node.Parent != usd::NoIndex && hidden[node.Parent])) != hidden[n]) return fail(std::format("is {} where the dump computes it {}", hidden[n] ? "hidden" : "shown", invisible ? "invisible" : "visible"));
        const auto bound = [&]() -> std::string {
            const auto line = std::ranges::find_if(prim.Computed, [](const std::string &l) { return l.starts_with("~ material full "); });
            if (line == prim.Computed.end()) return "<none>";
            const auto path = line->substr(16u);
            return path == "-" ? std::string{} : path;
        }();
        if (const auto *shape = std::get_if<usd::Shape>(&node.Content)) {
            const auto &material = usd::FullMaterialPath(shape->Slot);
            if (bound != "<none>" && DumpPath(prims, stage, material) != bound) return fail(std::format("binds {} where the dump binds {}", material, bound));
            std::string_view missing;
            usd::ShapeFields(prim.Type, [&](std::string_view name, ChannelTarget target, double) {
                if (prim.FirstSamples.contains(name) && !std::ranges::contains(shape->Tracks, target, &AnimationChannel::Target)) missing = name;
            });
            if (!missing.empty()) return fail(std::format("missing animation for {}", missing));
        }
        // Match each default-time transform to a distinct instance after placing the prototype root.
        // Allow 2e-3 because OpenUSD treats half-precision orientations as unit quaternions.
        // Invalid arrays produce no reference transforms.
        if (const auto *instancer = std::get_if<usd::PointInstancer>(&node.Content)) {
            std::vector<numeric::mat4> placed;
            for (const auto &points : instancer->Points) {
                const auto &prototype = scene->Prototypes[points.Prototype];
                const auto root = std::ranges::find(prototype.Roots, prototype.Path, [&](uint32_t r) { return scene->Nodes[r].Path; });
                const auto base = root == prototype.Roots.end() ? numeric::mat4{1.f} : scene->Nodes[*root].Transform;
                for (auto row : points.Rows) placed.push_back(ToMatrix(instancer->Placements[row].Pose) * base);
            }
            const auto line = std::ranges::find_if(prim.Computed, [](const std::string &l) { return l.starts_with("~ instances initial ") || l.starts_with("~ instances default "); });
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
        if (!mesh.Fields.empty()) {
            for (const auto &[path, field] : prims) {
                if (field.Type != "OpenVDBAsset" || !path.starts_with(found->first + "/")) continue;
                const auto first = field.FirstSamples.find("filePath");
                const std::string_view file{first == field.FirstSamples.end() ? field.Defaults.at("filePath") : first->second};
                const auto reads = [&](const VoxelGrid &grid) { return field.Defaults.at("fieldName") == std::format("\"{}\"", grid.Grid) && file.ends_with(std::filesystem::path{grid.File}.filename().string()); };
                if (std::ranges::none_of(mesh.Fields, reads)) return fail(std::format("reads no grid from {}", path));
            }
            continue;
        }
        if (mesh.Splats) {
            const auto time = mesh.Samples.Times.empty() ? usd::Time{} : mesh.Samples.Times.front();
            const auto splats = usd::ReadSplats(*usd::PrimAt(stage, node.Path), {}, time, [](std::string) {});
            if (!splats || !SameSplats(*splats, *mesh.Splats, {scale, z_up})) return fail("converts its splats otherwise than its axes");
        }
        // Use the first sample of each mesh array for animated points.
        const bool sampled = prim.FirstSamples.contains("points");
        const auto defaults = [&](std::string_view name) {
            if (const auto f = prim.FirstSamples.find(name); sampled && f != prim.FirstSamples.end()) return std::string_view{f->second};
            const auto f = prim.Defaults.find(name);
            return f == prim.Defaults.end() ? std::string_view{} : std::string_view{f->second};
        };
        const auto [point_count, point_hash] = CountAndHash(defaults("points"));
        if (point_count != mesh.Data.Positions.size()) return fail(std::format("has {} points where the dump has {}", mesh.Data.Positions.size(), point_count));
        if (scale == 1.0 && !mesh.Splats) {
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
            if (name == "normals" || IsDisplayName(name) || name.starts_with("skel:")) continue;
            const bool held = std::ranges::any_of(mesh.Splats ? mesh.Splats->Attributes : mesh.Attrs.Custom, [&](const CustomAttribute &a) { return NameView(a.Name) == name; });
            const bool reported = std::ranges::any_of(scene->Problems, [&](const std::string &problem) { return problem.contains(node.Path) || problem.starts_with("Primvars of type"); });
            // Preserve string and token primvars on their authoring prims.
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

std::string ReadFailure(const Entry &entry) {
    if (entry.Status.empty()) return "has no dump";
    if (entry.Status == "excluded") return {};
    if (entry.Status == "error") return "reference dump failed";
    const auto path = SourceDir / entry.Path;
    const auto stage = usd::Open(path);
    if (entry.Status == "crash") {
        if (stage) (void)usd::ReadScene(*stage);
        return {};
    }
    const bool opens = entry.Status == "ok";
    if (stage.has_value() != opens) return opens ? "does not open" : "opens";
    if (!stage) return {};
    const auto expected = File::ReadAsString(OracleDir / (entry.Path + ".ok")).value_or("");
    const auto actual = Dumper{.RootDir = std::filesystem::absolute(path).parent_path().lexically_normal()}.Dump(*stage);
    const auto left = WithoutComputed(expected), right = WithoutComputed(actual);
    if (auto difference = FirstDifference(Split(left, '\n'), Split(right, '\n'), SameRead); !difference.empty()) return difference;
    const auto same_schema = [](std::string_view x, std::string_view y) { return SameNumbers(x, y, 1e-6, 1.0, true); };
    if (auto difference = FirstDifference(SchemaLines(expected), SchemaLines(actual), same_schema); !difference.empty()) return "schema" + difference;
    if (auto difference = SceneDifference(expected, *stage); !difference.empty()) return "scene " + difference;
    return FirstDifference(ReadShading(expected), StageShading(*stage), std::ranges::equal_to{});
}

// Share the next task counter and ordered manifest indices through the mapped dir/tasks file.
// Write failures to dir/<task>.
[[noreturn]] void RunWorker(const std::filesystem::path &dir) {
    const auto manifest = Manifest();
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
    // Bypass suite execution at process exit.
    std::_Exit(0);
}
} // namespace

int main(int argc, const char **argv) {
    if (argc > 1) {
        const std::string_view first{argv[1]};
        if (argc == 3 && first == "--usd-worker") RunWorker(argv[2]);
        boost::ut::cfg<boost::ut::override> = {.filter = first};
    }
    Paths::Init(MESHEDITOR_BUILD_DIR, MESHEDITOR_BUILD_DIR);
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
        std::vector<std::pair<size_t, uint32_t>> costs(manifest.size());
        ParallelFor(uint32_t(manifest.size()), [&](uint32_t i) { costs[i] = {ReadCost(manifest[i]), i}; });
        std::ranges::sort(costs, std::greater{});
        std::vector<uint32_t> tasks{0};
        for (const auto &[cost, i] : costs) tasks.push_back(i);
        expect(File::WriteAtomic(dir.Path / "tasks", std::as_bytes(std::span{tasks})).has_value());
        // Use worker processes because closing stages on multiple threads can crash OpenUSD's notice registry.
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
