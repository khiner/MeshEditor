#include "render/Image.h"
#include "File.h"
#include "Variant.h"
#include "action/Errors.h"
#include "mesh/MeshStore.h"
#include "project/Assets.h"
#include "render/GpuBuffers.h"
#include "render/MaterialComponents.h"

#include "state/Registry.h"

#include <charconv>
#include <format>

namespace {
struct FrameToken {
    size_t Start, End;
    unsigned Width;
};
std::optional<FrameToken> FindFrame(std::string_view file) {
    for (auto start = file.find('{'); start != file.npos; start = file.find('{', start + 1)) {
        auto pos = start + 1;
        unsigned width = 0;
        while (pos < file.size() && file[pos] >= '0' && file[pos] <= '9') {
            width = std::min(64u, width * 10 + unsigned(file[pos] - '0'));
            ++pos;
        }
        if (file.substr(pos).starts_with("frame}")) return FrameToken{start, pos + 6, width};
    }
    return {};
}
} // namespace
// Decode untagged 8-bit RGB and RGBA images from sRGB.
bool AutoSrgb(std::span<const std::byte> bytes) {
    const auto *u8 = reinterpret_cast<const uint8_t *>(bytes.data());
    switch (SniffMimeType(bytes)) {
        case MimeType::PNG: return bytes.size() > 25 && u8[24] == 8u && (u8[25] == 2u || u8[25] == 3u || u8[25] == 6u);
        case MimeType::JPEG:
            for (size_t i = 2; i + 9 < bytes.size();) {
                if (u8[i] != 0xFF) return false;
                const auto marker = u8[i + 1];
                if (marker >= 0xC0 && marker <= 0xCF && marker != 0xC4 && marker != 0xC8 && marker != 0xCC) return u8[i + 4] == 8u && (u8[i + 9] == 3u || u8[i + 9] == 4u);
                i += 2u + (size_t(u8[i + 2]) << 8u | u8[i + 3]);
            }
            return false;
        case MimeType::WEBP:
        case MimeType::HEIF: return true;
        default: return false;
    }
}

bool IsSequence(std::string_view file) { return FindFrame(file).has_value(); }
std::string FrameFile(std::string_view file, int64_t frame) {
    std::string result;
    while (auto token = FindFrame(file)) {
        result += file.substr(0, token->Start);
        result += token->Width ? std::format("{:0{}}", frame, token->Width) : std::to_string(frame);
        file.remove_prefix(token->End);
    }
    result += file;
    return result;
}
std::optional<int64_t> ImageFrame(double frame, int offset, std::string_view range, std::string_view action) {
    const int64_t n = int64_t(std::floor(frame)) + offset;
    if (range.empty()) return n;
    int lo, hi;
    const auto end = range.data() + range.size();
    const auto first = std::from_chars(range.data(), end, lo);
    if (first.ec != std::errc{} || first.ptr == end || *first.ptr != '-') return {};
    const auto last = std::from_chars(first.ptr + 1, end, hi);
    if (last.ec != std::errc{} || last.ptr != end || hi < lo) return {};
    if (n >= lo && n <= hi) return n;
    if (action == "clamp") return std::clamp<int64_t>(n, lo, hi);
    if (action != "mirror" && action != "periodic") return {};
    if (lo == hi) return lo;
    const int64_t width = int64_t(hi) - lo;
    const auto period = action == "mirror" ? 2 * width : width + 1;
    const auto i = ((n - lo) % period + period) % period;
    return lo + (i > width ? period - i : i);
}

void Reset(EmbeddedImageNames &names, state::Registry &) { names = {}; }

void NormalizeNearness(std::span<float> values) {
    constexpr float Farthest{.15f};
    float low = std::numeric_limits<float>::max(), high = 0.f;
    for (const auto value : values) {
        if (value > 0.f) low = std::min(low, value), high = std::max(high, value);
    }
    for (auto &value : values) value = value > 0.f ? std::lerp(Farthest, 1.f, high > low ? (value - low) / (high - low) : 1.f) : 0.f;
}

state::Entity AddImage(state::Registry &r, std::variant<std::string, std::vector<std::byte>> source, MimeType mime_type, std::string name, bool tile, bool upright) {
    if (std::holds_alternative<std::vector<std::byte>>(source)) {
        if (name.empty()) name = "Image";
        auto &names = r.Resources.get<EmbeddedImageNames>();
        if (names.Stale) {
            names = {};
            for (const auto [_, image] : r.view<const Image>().each()) {
                if (std::holds_alternative<std::vector<std::byte>>(image.Source)) ++names.Counts[image.Name];
            }
        }
        const std::filesystem::path path{name};
        for (uint32_t n = 1; names.Counts.contains(name); ++n) name = (path.parent_path() / std::format("{}_{}{}", path.stem().string(), n, path.extension().string())).string();
    }
    const auto slot = r.Resources.get<mtl::BindlessSet>().TryAllocate(SlotType::Texture);
    if (slot == InvalidSlot) {
        auto message = std::format("The document holds more than {} images, which is as many as Metal binds at once.", SlotCapacity(SlotType::Texture));
        if (const auto &messages = r.Resources.get<const action::Errors>().Messages; messages.empty() || messages.back() != message) action::FailDocument(r, std::move(message));
    }
    const auto e = r.create();
    r.emplace<Image>(e, std::move(source), mime_type, std::move(name), slot, tile, upright);
    return e;
}

std::expected<state::Entity, std::string> AddImageFile(state::Registry &r, const std::filesystem::path &path, bool tile) {
    const auto bytes = File::ReadHead(project::ResolveAsset(r, path), 1u << 16u);
    if (!bytes) return std::unexpected{std::format("Cannot read image '{}': {}", path.string(), bytes.error())};
    const auto mime = SniffMimeType(*bytes);
    if (mime == MimeType::None) return std::unexpected{std::format("Image '{}' is not in a supported format", path.string())};
    return AddImage(r, project::AssetReference(r, path).string(), mime, path.filename().string(), tile, !tile);
}

bool IsDocumentImage(const state::Registry &r, state::Entity e, bool tiled) {
    if (const auto *image = r.try_get<const Image>(e)) return !image->Tile && (tiled || image->Slot != InvalidSlot);
    return tiled && r.all_of<Udim>(e);
}
void AppendDocumentImages(const state::Registry &r, std::vector<state::Entity> &images, bool tiled) {
    if (tiled) images.append_range(r.view<const Udim>());
    for (const auto [e, image] : r.view<const Image>().each())
        if (IsDocumentImage(r, e, tiled)) images.push_back(e);
}

std::string ImageFile(const state::Registry &r, state::Entity entity) {
    if (!r.valid(entity)) return {};
    if (const auto *set = r.try_get<const Udim>(entity)) return set->Pattern.empty() ? set->Name : project::ResolveAsset(r, set->Pattern).string();
    const auto *image = r.try_get<const Image>(entity);
    if (!image) return {};
    const auto *path = std::get_if<std::string>(&image->Source);
    return path ? project::ResolveAsset(r, *path).string() : image->Name;
}

state::Entity ImageAt(const state::Registry &r, uint32_t slot) {
    if (slot == InvalidSlot) return state::Null;
    for (const auto [e, image] : r.view<const Image>().each()) {
        if (image.Slot == slot) return e;
    }
    return state::Null;
}

std::expected<ImageHeader, std::string> ImageHeaderOf(const state::Registry &r, const Image &image) {
    if (const auto *path = std::get_if<std::string>(&image.Source)) return ReadImageFileHeader(project::ResolveAsset(r, *path), image.Name, image.Upright);
    return ReadImageHeader(std::get<std::vector<std::byte>>(image.Source), image.Name, image.Upright);
}

std::expected<std::span<const std::byte>, std::string> EncodedImageBytes(const state::Registry &r, const Image &image, std::vector<std::byte> &storage) {
    return std::visit(
        overloaded{
            [&](const std::string &path) -> std::expected<std::span<const std::byte>, std::string> {
                auto file = File::Read(project::ResolveAsset(r, path));
                if (!file) return std::unexpected{std::move(file.error())};
                storage = std::move(*file);
                return std::span<const std::byte>{storage};
            },
            [](const std::vector<std::byte> &bytes) -> std::expected<std::span<const std::byte>, std::string> { return std::span{bytes}; },
        },
        image.Source
    );
}

std::optional<DecodedImage> DecodeImageRgba8(const state::Registry &r, state::Entity entity) {
    const auto *image = r.valid(entity) ? r.try_get<const Image>(entity) : nullptr;
    if (!image) return {};
    std::vector<std::byte> storage;
    const auto bytes = EncodedImageBytes(r, *image, storage);
    if (!bytes) return {};
    auto decoded = DecodeImageRgba8(*bytes, image->Name, image->Upright);
    return decoded ? std::optional{std::move(*decoded)} : std::nullopt;
}

std::optional<NormalMapRef> MeshMaterialNormalMap(const state::Registry &r, state::Entity mesh_entity) {
    const auto mesh = TryGetMesh(r, mesh_entity);
    if (!mesh) return {};
    const auto &meshes = r.Resources.get<const MeshStore>();
    const auto materials = meshes.Arenas().PrimitiveMaterials.Get(meshes.Get(mesh->GetStoreId()).PrimitiveMaterials);
    if (materials.empty()) return {};

    // Material bindings contain the remapped GPU indices.
    const uint32_t material = materials.front();
    if (material >= r.Resources.get<const MaterialRecords>().Count<PBRMaterial>()) return {};
    const auto &pbr = r.Resources.get<const MaterialRecords>().GetSpan<PBRMaterial>()[material];
    const auto image = ImageAt(r, pbr.NormalTexture.Slot);
    if (image == state::Null) return {};
    return NormalMapRef{.ImageEntity = image, .Uv = TextureUvNames(r)[pbr.NormalTexture.TexCoord], .Scale = pbr.NormalScale};
}
