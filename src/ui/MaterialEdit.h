#pragma once

#include "action/Object.h"
#include "render/GpuBufferOps.h"
#include "render/Image.h"
#include "render/MaterialComponents.h"
#include "ui/ChoiceCombo.h"
#include "ui/FieldEdit.h"

#include <format>

namespace ui {
// Use UpdateMaterial on the material entity that owns the animation channels.
template<auto... Prefix>
struct MaterialEdit : FieldWidgets<Prefix...> {
    MaterialEdit(state::Registry &r, state::Entity material) : R{r}, Material{material}, Index{r.get<const ::Material>(material).Index} {}

    state::Registry &R;
    state::Entity Material;
    uint32_t Index;

    template<auto... More>
    MaterialEdit<Prefix..., More...> Sub() const { return {R, Material}; }

    template<auto... Ms>
    auto Action(action::detail::last_field<Prefix..., Ms...> value) const {
        static_assert(std::same_as<action::detail::first_class<Prefix..., Ms...>, PBRMaterial>, "MaterialEdit edits PBRMaterial fields");
        return action::object::UpdateMaterial<action::detail::last_field<Prefix..., Ms...>>{Material, action::detail::FieldOffset<Prefix..., Ms...>(), std::move(value)};
    }

    template<auto... Ms>
    auto Read() const { return field::Get<Prefix..., Ms...>(GetMaterials(R)[Index]); }

    template<auto... Ms>
    bool Run(auto widget, bool = false, ChannelTarget channel = detail::Channel<Prefix..., Ms...>()) {
        using Field = action::detail::last_field<Prefix..., Ms...>;
        return detail::RunField(
            R, Material, channel, Read<Ms...>(), widget,
            false, false, [&](action::Target, const Field &v) { action::Emit(Action<Ms...>(v), action::Phase::Stage); }
        );
    }

    template<auto... Ms>
    void Set(action::detail::last_field<Prefix..., Ms...> value) const { action::Emit(Action<Ms...>(std::move(value))); }
};

MaterialEdit(state::Registry &, state::Entity) -> MaterialEdit<>;

namespace detail {
// Share the slot order across all fields. Empty, closed pickers need no image list.
inline bool TextureChoice(const state::Registry &r, uint32_t &slot, std::vector<const ::Image *> &images) {
    const auto choices = [&]() -> const auto & {
        if (images.empty()) {
            images.push_back(nullptr);
            for (const auto [_, image] : r.view<const ::Image>().each())
                if (!image.Tile) images.push_back(&image);
            std::ranges::sort(images.begin() + 1, images.end(), {}, &::Image::Slot);
        }
        return images;
    };
    const ::Image missing{.Slot = slot};
    const ::Image *current = nullptr;
    if (slot != InvalidSlot) {
        const auto &list = choices();
        const auto it = std::ranges::lower_bound(list.begin() + 1, list.end(), slot, {}, &::Image::Slot);
        current = it != list.end() && (*it)->Slot == slot ? *it : &missing;
    }
    const auto name = [&](const ::Image *image) {
        if (!image) return std::string{"None"};
        if (image == &missing) return std::format("Missing image {}", slot);
        return image->Name.empty() ? std::format("Image {}", image->Slot) : image->Name;
    };
    const auto before = slot;
    ChoiceCombo("Texture", current, choices, name, [&](const ::Image *image) { slot = image ? image->Slot : InvalidSlot; });
    return slot != before;
}
// List the names textures already read, then the other texture coordinates on meshes.
inline std::vector<std::string> TextureUvChoices(const state::Registry &r) {
    auto names = TextureUvNames(r);
    const auto &meshes = r.Resources.get<const MeshStore>();
    for (uint32_t id = 0; id < meshes.RecordCount(); ++id) {
        meshes.ForEachNamedAttribute(id, [&](uint32_t, const NamedAttribute &a) {
            if (IsTexcoord(a) && !std::ranges::contains(names, a.NameView())) names.emplace_back(a.NameView());
        });
    }
    return names;
}
template<auto... Prefix>
void DrawTextureRead(MaterialEdit<Prefix...> &e) {
    std::vector<std::string> uvs;
    const auto choices = [&]() -> const auto & { return uvs.empty() ? uvs = TextureUvChoices(e.R) : uvs; };
    ChoiceCombo("UV map", TextureUvNames(e.R)[e.template Read<&TextureInfo::TexCoord>()], choices, std::identity{}, [&](const std::string &name) {
        action::Emit(action::object::SetTextureUv{e.Material, action::detail::FieldOffset<Prefix..., &TextureInfo::TexCoord>(), name});
    });
    if (ImGui::IsItemHovered()) {
        constexpr auto &spec = field::ChainSpecOf<Prefix..., &TextureInfo::TexCoord>;
        Hovered.Label = spec.Label;
        Hovered.Help = spec.Help;
    }
    e.template Draw<&TextureInfo::Sampling>([](const char *, uint16_t &bits) {
        auto sampling = UnpackSampling(bits);
        bool changed = false;
        field::ForEach(sampling, [&]<size_t I>(auto &value, std::integral_constant<size_t, I>) {
            constexpr auto &spec = Spec<TextureSampling, I>;
            changed |= DrawField(spec.Label, value, spec);
        });
        if (changed) bits = PackSampling(sampling);
        return changed;
    });
    e.template Draw<&TextureInfo::UvOffset>();
    e.template Draw<&TextureInfo::UvScale>();
    e.template Draw<&TextureInfo::UvRotation>();
}
} // namespace detail

template<auto... Members>
void DrawMaterialTexture(MaterialEdit<Members...> value, std::vector<const ::Image *> &images) {
    constexpr bool channel = std::same_as<action::detail::last_field<Members...>, TextureChannel>;
    auto texture = [&] {
        if constexpr (channel) return value.template Sub<&TextureChannel::Texture>();
        else return value;
    }();
    texture.template Draw<&TextureInfo::Slot>([&](const char *, uint32_t &slot) { return detail::TextureChoice(texture.R, slot, images); });
    if (ImGui::IsItemHovered()) {
        Hovered.Label = "Texture";
        Hovered.Help = field::ChainSpecOf<Members...>.Help;
    }
    if (texture.template Read<&TextureInfo::Slot>() != InvalidSlot && ImGui::TreeNode("Mapping")) {
        if constexpr (channel) value.template Draw<&TextureChannel::Channel>();
        detail::DrawTextureRead(texture);
        ImGui::TreePop();
    }
}
} // namespace ui
