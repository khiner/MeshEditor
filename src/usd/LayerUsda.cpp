#include "usd/LayerFormats.h"

#include "File.h"

#include <cmath>
#include <ostream>

// Write shortest round-trip numerals per AOUSD Core 1.0.1 §16.2.
namespace usd {
void AppendQuoted(std::string &out, std::string_view s) {
    out.push_back('"');
    for (const auto c : s) {
        switch (c) {
            case '"': out.append("\\\""); break;
            case '\\': out.append("\\\\"); break;
            case '\n': out.append("\\n"); break;
            case '\r': out.append("\\r"); break;
            case '\t': out.append("\\t"); break;
            default:
                if (uint8_t(c) < 0x20) out.append(std::format("\\x{:02x}", uint8_t(c)));
                else out.push_back(c);
        }
    }
    out.push_back('"');
}

namespace {
struct Printer {
    std::ostream &Stream;
    std::string Out{};
    bool InMetadata{};
    void Flush() {
        Stream.write(Out.data(), std::streamsize(Out.size()));
        Out.clear();
    }
    int Depth{0};

    void Indent() { Out.append(size_t(Depth) * 4u, ' '); }
    void Number(auto v) {
        if constexpr (std::is_floating_point_v<decltype(v)>) {
            if (std::isnan(v)) return Out.append("nan"), void();
            if (std::isinf(v)) return Out.append(v < 0 ? "-inf" : "inf"), void();
        }
        char buffer[32];
        const auto end = std::to_chars(buffer, buffer + sizeof buffer, v).ptr;
        Out.append(buffer, end);
    }
    void Quoted(std::string_view s) { AppendQuoted(Out, s); }
    // Triple-delimit paths containing @ and escape each embedded @@@.
    void Asset(std::string_view s) {
        if (!s.contains('@')) return Out.append("@").append(s).append("@"), void();
        Out.append("@@@");
        for (size_t i = 0; i < s.size();) {
            if (s.substr(i, 3) == "@@@") Out.append("\\@@@"), i += 3;
            else Out.push_back(s[i++]);
        }
        Out.append("@@@");
    }
    void Path(std::string_view p) { Out.append("<").append(p).append(">"); }
    void List(char open, char close, size_t count, auto &&each) {
        Out.push_back(open);
        for (size_t i = 0; i < count; ++i) {
            if (i) Out.append(", ");
            each(i);
            if (!InMetadata && Out.size() >= 256 * 1024) Flush();
        }
        Out.push_back(close);
    }

    void TextElement(Storage type, std::string_view s) {
        if (type == UsdStorageAsset) Asset(s);
        else Quoted(s);
    }
    void Flat(Storage type, const std::byte *bytes, size_t count, bool array) {
        WithComponent(type, [&]<class T>() {
            const auto n = ElementSize(type) / sizeof(T);
            const auto number = [&](size_t i) {
                T v;
                std::memcpy(&v, bytes + i * sizeof(T), sizeof v);
                if constexpr (std::same_as<T, Half>) Number(float(v));
                else if constexpr (std::same_as<T, bool> || std::same_as<T, uint8_t>) Number(uint32_t(v));
                else Number(v);
            };
            const auto element = [&](size_t i) {
                const auto start = i * n;
                if (n == 1) return number(start);
                if (type >= UsdStorageMatrix2d && type <= UsdStorageMatrix4d) {
                    const size_t width = type - UsdStorageMatrix2d + 2;
                    return List('(', ')', width, [&](size_t r) { List('(', ')', width, [&](size_t c) { number(start + r * width + c); }); });
                }
                // Quaternion real components come first in the text format.
                const bool quat = type >= UsdStorageQuath && type <= UsdStorageQuatd;
                List('(', ')', n, [&](size_t k) { number(start + (quat ? (k + 3) % 4 : k)); });
            };
            if (array) List('[', ']', count, element);
            else element(0);
        });
    }
    void Print(const Value &v) {
        if (v.Type == UsdStorageDictionary) return Dictionary(v.Entries);
        if (v.Type == UsdStorageUnsupported) return Out.append("None"), void();
        if (const auto size = ElementSize(v.Type)) return Flat(v.Type, v.Bytes.data(), v.Bytes.size() / size, v.IsArray);
        if (!v.IsArray && v.Type != UsdStorageTokenList) return TextElement(v.Type, v.Texts.front());
        List('[', ']', v.Texts.size(), [&](size_t i) { TextElement(v.Type, v.Texts[i]); });
    }
    void Print(const Datum &d) {
        if (const auto *a = std::get_if<ArrayValue>(&d)) return Flat(a->Type, a->Bytes.get(), a->Count, true);
        Print(std::get<Value>(d));
    }
    void PrintMetadata(const Value &v) {
        if (v.Type == UsdStorageBool && !v.IsArray) return Out.append(v.Bytes[0] != std::byte{0} ? "true" : "false"), void();
        Print(v);
    }
    void Dictionary(const std::map<std::string, Value> &entries) {
        const auto write = [&](this const auto &self, const DictionaryTree &tree) -> void {
            Out.append("{\n");
            ++Depth;
            for (const auto &[key, child] : tree.Children) {
                Indent();
                if (!child.Leaf) {
                    Out.append("dictionary ");
                    Quoted(key);
                    Out.append(" = ");
                    self(child);
                } else {
                    Out.append(StorageNames[child.Leaf->Type]);
                    if (child.Leaf->IsArray || child.Leaf->Type == UsdStorageTokenList) Out.append("[]");
                    Out.push_back(' ');
                    Quoted(key);
                    Out.append(" = ");
                    PrintMetadata(*child.Leaf);
                }
                Out.push_back('\n');
            }
            --Depth;
            Indent();
            Out.push_back('}');
        };
        write(TreeOf(entries));
    }

    void PathList(std::span<const std::string> paths) {
        if (paths.empty()) return Out.append("None"), void();
        if (paths.size() == 1) return Path(paths.front());
        List('[', ']', paths.size(), [&](size_t i) { Path(paths[i]); });
    }
    void Arcs(std::span<const ArcTarget> arcs) {
        List('[', ']', arcs.size(), [&](size_t i) {
            // Write empty paths for internal arcs targeting the default prim.
            if (!arcs[i].Asset.empty()) Asset(arcs[i].Asset);
            if (arcs[i].Asset.empty() || !arcs[i].PrimPath.empty()) Path(arcs[i].PrimPath);
        });
    }
    void Strings(std::span<const std::string> strings) {
        List('[', ']', strings.size(), [&](size_t i) { Quoted(strings[i]); });
    }

    void MetadataBlock(auto &&lines) {
        std::string body;
        std::swap(body, Out);
        ++Depth;
        InMetadata = true;
        lines();
        InMetadata = false;
        --Depth;
        std::swap(body, Out);
        if (body.empty()) return;
        Out.append(" (\n").append(body);
        Indent();
        Out.push_back(')');
    }
    void Line(std::string_view key, auto &&value) {
        Indent();
        Out.append(key).append(" = ");
        value();
        Out.push_back('\n');
    }
    // Write order metadata as a body reorder statement and comments as bare strings.
    void Metadata(const std::map<std::string, Value> &metadata) {
        for (const auto &[key, value] : metadata) {
            if (key == "comment") {
                Indent();
                Quoted(value.Texts.front());
                Out.push_back('\n');
            } else if (key != "propertyOrder" && key != "primOrder") {
                Line(key == "documentation" ? "doc" : key, [&] { PrintMetadata(value); });
            }
        }
    }
    void Reorders(const Spec &spec, std::string_view children) {
        for (const auto &[key, statement] : {std::pair{"primOrder", children}, std::pair{"propertyOrder", std::string_view{"properties"}}}) {
            if (const auto found = spec.Metadata.find(key); found != spec.Metadata.end()) {
                Indent();
                Out.append("reorder ").append(statement).append(" = ");
                Strings(found->second.Texts);
                Out.push_back('\n');
            }
        }
    }
    void PrimMetadata(const Layer &layer, const Spec &spec) {
        if (!spec.ClipSets.empty()) Line("clipSets", [&] { Strings(spec.ClipSets); });
        if (spec.ApiSchemas && !spec.ApiSchemas->empty()) Line("prepend apiSchemas", [&] { Strings(*spec.ApiSchemas); });
        if (!spec.InactiveIds.empty()) Line("inactiveIds", [&] {
            List('[', ']', spec.InactiveIds.size(), [&](size_t i) { Number(spec.InactiveIds[i]); });
        });
        if (!spec.References.empty()) Line("prepend references", [&] { Arcs(spec.References); });
        if (!spec.VariantSelections.empty()) {
            Line("variants", [&] {
                Out.append("{\n");
                ++Depth;
                for (const auto &[set, variant] : spec.VariantSelections) {
                    Indent();
                    Out.append("string ");
                    Out.append(set).append(" = ");
                    Quoted(variant);
                    Out.push_back('\n');
                }
                --Depth;
                Indent();
                Out.push_back('}');
            });
        }
        if (!spec.VariantSets.empty()) Line("prepend variantSets", [&] { List('[', ']', spec.VariantSets.size(), [&](size_t i) { Quoted(layer.Specs[spec.VariantSets[i]].Name); }); });
        Metadata(spec.Metadata);
    }

    void Attribute(const Spec &spec) {
        const auto head = [&] {
            Indent();
            if (spec.Custom) Out.append("custom ");
            if (spec.Uniform) Out.append("uniform ");
            Out.append(spec.TypeName).push_back(' ');
            Out.append(spec.Name);
        };
        head();
        if (spec.Default) {
            Out.append(" = ");
            Print(*spec.Default);
        }
        MetadataBlock([&] { Metadata(spec.Metadata); });
        Out.push_back('\n');
        if (spec.Paths) {
            head();
            Out.append(".connect = ");
            PathList(*spec.Paths);
            Out.push_back('\n');
        }
        if (spec.Spline) {
            head();
            Out.append(".spline = {\n").append(CurveText(spec.Spline, Depth));
            Indent();
            Out.append("}\n");
        }
        if (!spec.Samples.empty()) {
            head();
            Out.append(".timeSamples = {\n");
            ++Depth;
            for (const auto &[time, datum] : spec.Samples) {
                Indent();
                Number(time);
                Out.append(": ");
                Print(datum);
                Out.append(",\n");
            }
            --Depth;
            Indent();
            Out.append("}\n");
        }
    }
    void Relationship(const Spec &spec) {
        Indent();
        if (spec.Custom) Out.append("custom ");
        Out.append("rel ").append(spec.Name);
        if (spec.Paths) {
            Out.append(" = ");
            PathList(*spec.Paths);
        }
        MetadataBlock([&] { Metadata(spec.Metadata); });
        Out.push_back('\n');
    }
    void Body(const Layer &layer, const Spec &spec) {
        Indent();
        Out.append("{\n");
        ++Depth;
        Reorders(spec, "nameChildren");
        for (const auto index : spec.Properties) {
            const auto &property = layer.Specs[index];
            if (property.Type == SpecType::Attribute) Attribute(property);
            else Relationship(property);
        }
        for (const auto index : spec.Prims) {
            Out.push_back('\n');
            Prim(layer, layer.Specs[index]);
        }
        for (const auto index : spec.VariantSets) {
            const auto &set = layer.Specs[index];
            Out.push_back('\n');
            Indent();
            Out.append("variantSet ");
            Quoted(set.Name);
            Out.append(" = {\n");
            ++Depth;
            for (const auto variant_index : set.Variants) {
                const auto &variant = layer.Specs[variant_index];
                Indent();
                Quoted(variant.Name);
                MetadataBlock([&] { PrimMetadata(layer, variant); });
                Out.push_back('\n');
                Body(layer, variant);
            }
            --Depth;
            Indent();
            Out.append("}\n");
        }
        --Depth;
        Indent();
        Out.append("}\n");
    }
    void Prim(const Layer &layer, const Spec &spec) {
        Indent();
        Out.append(spec.Specifier == UsdSpecifierDef ? "def" : spec.Specifier == UsdSpecifierOver ? "over" :
                                                                                                    "class");
        if (!spec.TypeName.empty()) Out.append(" ").append(spec.TypeName);
        Out.push_back(' ');
        Quoted(spec.Name);
        MetadataBlock([&] { PrimMetadata(layer, spec); });
        Out.push_back('\n');
        Body(layer, spec);
    }
};
} // namespace

bool WriteUsda(const Layer &layer, const std::filesystem::path &path) {
    return bool(File::WriteAtomic(path, [&](std::ostream &stream) {
        Printer t{stream};
        // Keep the header on a separate line before metadata.
        unsigned version = 0;
        for (const auto &spec : layer.Specs)
            if (spec.Spline) version = std::max(version, std::array{0u, 0u, 1u, 3u, 4u}[CurveVersion(spec.Spline)]);
        t.Out.append(std::format("#usda 1.{}\n", version));
        const auto &root = layer.Specs.front();
        t.MetadataBlock([&] { t.Metadata(root.Metadata); });
        t.Out.push_back('\n');
        t.Reorders(root, "rootPrims");
        for (const auto index : root.Prims) {
            t.Out.push_back('\n');
            t.Prim(layer, layer.Specs[index]);
        }
        t.Flush();
        return bool(stream);
    }));
}
} // namespace usd
