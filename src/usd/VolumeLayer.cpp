#include "usd/VolumeLayer.h"

#include "File.h"
#include "usd/Kept.h"
#include "usd/LayerFormats.h"
#include "volume/Vdb.h"

namespace usd {
namespace {
constexpr std::string_view Digits{"0123456789"};

std::pair<std::string_view, std::string_view> SplitNumber(std::string_view stem) {
    const auto last = stem.find_last_not_of(Digits);
    const auto split = last == stem.npos ? 0 : last + 1;
    return {stem.substr(0, split), stem.substr(split)};
}
std::map<int64_t, std::filesystem::path> SequenceOf(const std::filesystem::path &path) {
    const auto stem = path.stem().string();
    const auto [prefix, number] = SplitNumber(stem);
    std::map<int64_t, std::filesystem::path> files;
    if (number.empty()) return files;
    std::error_code error;
    for (const auto &entry : std::filesystem::directory_iterator{path.parent_path(), error}) {
        if (entry.path().extension() != path.extension()) continue;
        const auto other = entry.path().stem().string();
        const auto [name, digits] = SplitNumber(other);
        int64_t frame;
        if (name == prefix && std::from_chars(digits.data(), digits.data() + digits.size(), frame).ec == std::errc{} && !digits.empty()) files.emplace(frame, entry.path());
    }
    return files;
}
} // namespace

std::optional<Stage> OpenAsset(const std::filesystem::path &path, double sequence_rate, std::span<const VariantChoice> choices, std::vector<std::string> *problems) {
    if (path.extension() != ".vdb") return Open(path, true, choices);
    const auto mapped = File::Map(path);
    const auto file = mapped ? vdb::Read(mapped->Bytes) : std::unexpected{mapped.error()};
    if (!file) return {};
    if (problems) problems->append_range(file->Unread);
    const auto files = SequenceOf(path);
    const bool sequence = files.size() > 1;
    const auto stem = path.stem().string();
    auto [title, number] = SplitNumber(stem);
    if (!sequence) title = stem;
    while (sequence && title.size() > 1 && std::string_view{"._- "}.contains(title.back())) title.remove_suffix(1);
    const auto root = PrimName(title);

    std::string text = std::format("#usda 1.0\n(\n    defaultPrim = \"{}\"\n    metersPerUnit = 1\n    upAxis = \"Y\"\n", root);
    std::string asset;
    if (sequence) {
        text += std::format("    startTimeCode = {}\n    endTimeCode = {}\n    timeCodesPerSecond = {}\n    framesPerSecond = {}\n", files.begin()->first, files.rbegin()->first, sequence_rate, sequence_rate);
        asset = "            asset filePath.timeSamples = {\n";
        for (const auto &[frame, frame_path] : files) asset += std::format("                {}: @@@{}@@@,\n", frame, frame_path.string());
        asset += "            }\n";
    } else asset = std::format("            asset filePath = @@@{}@@@\n", path.string());
    text += std::format(")\ndef Volume \"{}\" (\n    prepend apiSchemas = [\"MaterialBindingAPI\"]\n)\n{{\n", root);

    std::map<std::string, uint32_t> named;
    std::vector<std::string> names; // Of the grids' prims
    const auto unused = [&](const std::string &name) {
        auto next = name;
        for (uint32_t i = 1; std::ranges::contains(names, next); ++i) next = std::format("{}_{}", name, i);
        return next;
    };
    std::string fields;
    for (uint32_t g = 0; g < file->Grids.size(); ++g) {
        const auto &grid = file->Grids[g];
        // The index counts all grids for a field without a name.
        const auto index = grid.Name.empty() ? g : named[grid.Name]++;
        const auto &name = names.emplace_back(unused(PrimName(grid.Name)));
        text += std::format("    rel field:{} = </{}/{}>\n", name, root, name);
        fields += std::format("    def OpenVDBAsset \"{}\"\n    {{\n{}            token fieldName = ", name, asset);
        AppendQuoted(fields, grid.Name);
        fields += '\n';
        if (index) fields += std::format("            int fieldIndex = {}\n", index);
        fields += "    }\n";
    }
    // Level sets have no fog to shade.
    const auto fog = [](const vdb::Grid &grid) { return grid.Class != vdb::GridClass::LevelSet && grid.Type != AttributeType::Bool; };
    const auto named_fog = [&](std::string_view name) { return std::ranges::find_if(file->Grids, [&](const auto &grid) { return grid.Name == name && fog(grid); }); };
    const auto field_of = [&](auto grid) -> const std::string & { return names[grid - file->Grids.begin()]; };
    const auto dense = named_fog("density"), emissive = named_fog("emission");
    if (const auto density = dense == file->Grids.end() ? std::ranges::find_if(file->Grids, [&](const auto &grid) { return fog(grid) && grid.Type != AttributeType::Vec3; }) : dense; density != file->Grids.end()) {
        const auto material = unused("material");
        text += std::format("    rel material:binding = </{0}/{1}>\n", root, material);
        fields += std::format(R"(    def Material "{1}"
    {{
        token outputs:mtlx:volume.connect = </{0}/{1}/standard_volume.outputs:out>
        def Shader "standard_volume"
        {{
            uniform token info:id = "ND_standard_volume"
            string inputs:density_field = "{2}"
{3}            token outputs:out
        }}
    }}
)",
                              root, material, field_of(density), emissive == file->Grids.end() ? std::string{} : std::format("            float inputs:emission = 1\n            string inputs:emission_field = \"{}\"\n", field_of(emissive)));
    }
    return OpenText(text + fields + "}\n");
}
} // namespace usd
