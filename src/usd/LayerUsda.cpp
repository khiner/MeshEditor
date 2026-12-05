#include "usd/LayerFormats.h"

#include "File.h"

#include <charconv>
#include <cmath>
#include <format>

// The text format of the AOUSD Core Specification 1.0.1, section 16.2, with each number in the shortest form that reads back as it is.
namespace usd {
namespace {
struct Printer {
    std::string Out{};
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
    void Quoted(std::string_view s) {
        Out.push_back('"');
        for (const auto c : s) {
            switch (c) {
                case '"': Out.append("\\\""); break;
                case '\\': Out.append("\\\\"); break;
                case '\n': Out.append("\\n"); break;
                case '\r': Out.append("\\r"); break;
                case '\t': Out.append("\\t"); break;
                default:
                    if (uint8_t(c) < 0x20) Out.append(std::format("\\x{:02x}", uint8_t(c)));
                    else Out.push_back(c);
            }
        }
        Out.push_back('"');
    }
    // An asset path that holds `@` takes triple delimiters, within which each `@@@` is escaped.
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
    // The `count` elements that `each` writes by index, separated by commas between the open and close characters.
    void List(char open, char close, size_t count, auto &&each) {
        Out.push_back(open);
        for (size_t i = 0; i < count; ++i) {
            if (i) Out.append(", ");
            each(i);
        }
        Out.push_back(close);
    }

    // One flat element, with a quaternion's real part first.
    void Element(Storage type, const std::byte *e) {
        const auto read = [&]<typename T>(size_t i) {
            T v;
            std::memcpy(&v, e + i * sizeof(T), sizeof v);
            return v;
        };
        const auto tuple = [&]<typename T>(size_t n, auto &&put, size_t first = 0) { List('(', ')', n, [&](size_t i) { put(read.template operator()<T>((first + i) % n)); }); };
        const auto number = [&](auto v) { Number(v); };
        const auto half = [&](Half v) { Number(float(v)); };
        const auto matrix = [&](size_t n) { List('(', ')', n, [&](size_t r) { List('(', ')', n, [&](size_t c) { Number(read.template operator()<double>(r * n + c)); }); }); };
        switch (type) {
            case UsdStorageBool: return Out.append(read.template operator()<bool>(0) ? "1" : "0"), void();
            case UsdStorageUChar: return Number(uint32_t(read.template operator()<uint8_t>(0)));
            case UsdStorageInt: return Number(read.template operator()<int32_t>(0));
            case UsdStorageUInt: return Number(read.template operator()<uint32_t>(0));
            case UsdStorageInt64: return Number(read.template operator()<int64_t>(0));
            case UsdStorageUInt64: return Number(read.template operator()<uint64_t>(0));
            case UsdStorageHalf: return half(read.template operator()<Half>(0));
            case UsdStorageFloat: return Number(read.template operator()<float>(0));
            case UsdStorageDouble:
            case UsdStorageTimeCode: return Number(read.template operator()<double>(0));
            case UsdStorageInt2: return tuple.template operator()<int32_t>(2, number);
            case UsdStorageInt3: return tuple.template operator()<int32_t>(3, number);
            case UsdStorageInt4: return tuple.template operator()<int32_t>(4, number);
            case UsdStorageHalf2: return tuple.template operator()<Half>(2, half);
            case UsdStorageHalf3: return tuple.template operator()<Half>(3, half);
            case UsdStorageHalf4: return tuple.template operator()<Half>(4, half);
            case UsdStorageFloat2: return tuple.template operator()<float>(2, number);
            case UsdStorageFloat3: return tuple.template operator()<float>(3, number);
            case UsdStorageFloat4: return tuple.template operator()<float>(4, number);
            case UsdStorageDouble2: return tuple.template operator()<double>(2, number);
            case UsdStorageDouble3: return tuple.template operator()<double>(3, number);
            case UsdStorageDouble4: return tuple.template operator()<double>(4, number);
            case UsdStorageQuath: return tuple.template operator()<Half>(4, half, 3);
            case UsdStorageQuatf: return tuple.template operator()<float>(4, number, 3);
            case UsdStorageQuatd: return tuple.template operator()<double>(4, number, 3);
            case UsdStorageMatrix2d: return matrix(2);
            case UsdStorageMatrix3d: return matrix(3);
            case UsdStorageMatrix4d: return matrix(4);
            default: return;
        }
    }
    void TextElement(Storage type, std::string_view s) {
        if (type == UsdStorageAsset) Asset(s);
        else Quoted(s);
    }
    void Flat(Storage type, const std::byte *bytes, size_t count, bool array) {
        const auto size = size_t(type == UsdStorageTimeCode ? 8 : UsdStorageSize(type));
        if (!array) return Element(type, bytes);
        List('[', ']', count, [&](size_t i) { Element(type, bytes + i * size); });
    }
    void Print(const Value &v) {
        if (v.Type == UsdStorageDictionary) return Dictionary(v.Entries);
        if (v.Type == UsdStorageUnsupported) return Out.append("None"), void();
        const bool text = v.Type == UsdStorageString || v.Type == UsdStorageToken || v.Type == UsdStorageTokenList || v.Type == UsdStorageAsset || v.Type == UsdStoragePathExpression;
        if (!text) {
            const auto size = size_t(v.Type == UsdStorageTimeCode ? 8 : UsdStorageSize(v.Type));
            return Flat(v.Type, v.Bytes.data(), v.Bytes.size() / size, v.IsArray);
        }
        if (!v.IsArray && v.Type != UsdStorageTokenList) return TextElement(v.Type, v.Texts.front());
        List('[', ']', v.Texts.size(), [&](size_t i) { TextElement(v.Type, v.Texts[i]); });
    }
    void Print(const Datum &d) {
        if (const auto *a = std::get_if<ArrayValue>(&d)) return Flat(a->Type, a->Bytes.get(), a->Count, true);
        Print(std::get<Value>(d));
    }
    // A metadata value, with booleans as words.
    void PrintMetadata(const Value &v) {
        if (v.Type == UsdStorageBool && !v.IsArray) return Out.append(v.Bytes[0] != std::byte{0} ? "true" : "false"), void();
        Print(v);
    }
    // A dictionary of the `:` separated leaf paths, nested by their keys, with each entry typed.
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
            // An arc within the layer writes its path even where empty, which targets the default prim.
            if (!arcs[i].Asset.empty()) Asset(arcs[i].Asset);
            if (arcs[i].Asset.empty() || !arcs[i].PrimPath.empty()) Path(arcs[i].PrimPath);
        });
    }
    void Strings(std::span<const std::string> strings) {
        List('[', ']', strings.size(), [&](size_t i) { Quoted(strings[i]); });
    }

    // Writes metadata lines in parentheses, or nothing where there are none.
    void MetadataBlock(auto &&lines) {
        std::string body;
        std::swap(body, Out);
        ++Depth;
        lines();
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
    // Order metadata is a reorder statement of the body instead.
    // A comment is a bare string.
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
        if (spec.ApiSchemas && !spec.ApiSchemas->empty()) Line("prepend apiSchemas", [&] { Strings(*spec.ApiSchemas); });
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
    // The properties, prims and variant sets of a prim or variant.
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
    Printer t;
    // The header is a line of its own, which the layer metadata follows.
    t.Out.append("#usda 1.0\n");
    const auto &root = layer.Specs.front();
    t.MetadataBlock([&] { t.Metadata(root.Metadata); });
    t.Out.push_back('\n');
    t.Reorders(root, "rootPrims");
    for (const auto index : root.Prims) {
        t.Out.push_back('\n');
        t.Prim(layer, layer.Specs[index]);
    }
    return bool(File::WriteAtomic(path, std::as_bytes(std::span{t.Out})));
}
} // namespace usd
