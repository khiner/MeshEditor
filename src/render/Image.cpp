#include "render/Image.h"
#include "File.h"
#include "Variant.h"
#include "action/Errors.h"
#include "mesh/MeshStore.h"
#include "metal/Bindless.h"
#include "project/Assets.h"
#include "render/GpuBuffers.h"

#include "state/Registry.h"

#include <format>

void Reset(EmbeddedImageNames &names, state::Registry &) { names = {}; }

state::Entity AddImage(state::Registry &r, std::variant<std::string, std::vector<std::byte>> source, MimeType mime_type, std::string name) {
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
    r.emplace<Image>(e, std::move(source), mime_type, std::move(name), slot);
    return e;
}

std::expected<state::Entity, std::string> AddImageFile(state::Registry &r, const std::filesystem::path &path) {
    const auto bytes = File::Read(project::ResolveAsset(r, path));
    if (!bytes) return std::unexpected{std::format("Cannot read image '{}': {}", path.string(), bytes.error())};
    const auto mime = SniffMimeType(*bytes);
    if (mime == MimeType::None) return std::unexpected{std::format("Image '{}' is not in a supported format", path.string())};
    return AddImage(r, project::AssetReference(r, path).string(), mime, path.filename().string());
}

state::Entity ImageAt(const state::Registry &r, uint32_t slot) {
    if (slot == InvalidSlot) return state::Null;
    for (const auto [e, image] : r.view<const Image>().each()) {
        if (image.Slot == slot) return e;
    }
    return state::Null;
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
    auto decoded = DecodeImageRgba8(*bytes, image->Name);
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
    return NormalMapRef{.ImageEntity = image, .TexCoord = pbr.NormalTexture.TexCoord, .Scale = pbr.NormalScale};
}
