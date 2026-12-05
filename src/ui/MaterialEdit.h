#pragma once

#include "action/Object.h"
#include "render/GpuBufferOps.h"
#include "render/Image.h"
#include "render/MaterialComponents.h"
#include "ui/FieldEdit.h"

#include <format>

namespace ui {
// Edits fields of the material entity's record through UpdateMaterial actions.
// The material's animation channels belong to its entity.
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
    auto Read() const { return ReadChain<Prefix..., Ms...>(GetMaterials(R)[Index]); }

    template<auto... Ms>
    bool Run(auto widget, bool = false) {
        using Field = action::detail::last_field<Prefix..., Ms...>;
        return detail::RunField(
            R, Material, detail::Channel<Prefix..., Ms...>(), Read<Ms...>(), widget,
            false, false, [&](action::Target, const Field &v) { action::Emit(Action<Ms...>(v), action::Phase::Stage); }
        );
    }

    template<auto... Ms>
    void Set(action::detail::last_field<Prefix..., Ms...> value) const { action::Emit(Action<Ms...>(std::move(value))); }
};

MaterialEdit(state::Registry &, state::Entity) -> MaterialEdit<>;

namespace detail {
// Draws the image combo of the edited texture, with the label and help of the field that holds it.
template<auto... Prefix>
void DrawTextureSlot(MaterialEdit<Prefix...> &e, const char *label, const char *help) {
    std::vector<std::pair<uint32_t, std::string>> images;
    const state::Registry &r = e.R;
    for (const auto [_, image] : r.view<const Image>().each()) images.emplace_back(image.Slot, image.Name.empty() ? std::format("Image {}", image.Slot) : image.Name);
    std::ranges::sort(images);
    e.template Run<&TextureInfo::Slot>([&](uint32_t &slot) {
        const auto match = std::ranges::find(images, slot, &std::pair<uint32_t, std::string>::first);
        const auto preview = match != images.end() ? match->second :
            slot == InvalidSlot                    ? std::string{"None"} :
                                                     std::format("Missing image {}", slot);
        const bool open = ImGui::BeginCombo(label, preview.c_str());
        if (ImGui::IsItemHovered()) {
            Hovered = {
                .Label = label,
                .Path = field::ChainPath<Prefix..., &TextureInfo::Slot>.c_str(),
                .Type = field::TypeName<uint32_t>.c_str(),
                .Help = help,
                .Spec = &field::ChainSpecOf<Prefix..., &TextureInfo::Slot>,
                .Key = detail::RunKey,
            };
        }
        if (!open) return false;
        bool changed = false;
        if (ImGui::Selectable("None", slot == InvalidSlot)) {
            slot = InvalidSlot;
            changed = true;
        }
        for (const auto &[image_slot, name] : images) {
            ImGui::PushID(int(image_slot));
            if (ImGui::Selectable(name.c_str(), slot == image_slot)) {
                slot = image_slot;
                changed = true;
            }
            ImGui::PopID();
        }
        ImGui::EndCombo();
        return changed;
    });
}
// Draws the wrap modes, filters and decoding of the edited texture's read.
template<auto... Prefix>
void DrawTextureSampling(MaterialEdit<Prefix...> &e) {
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
}
template<auto... Prefix>
void DrawTextureRead(MaterialEdit<Prefix...> &e) {
    e.template Draw<&TextureInfo::TexCoord>();
    DrawTextureSampling(e);
    e.template Draw<&TextureInfo::UvOffset>();
    e.template Draw<&TextureInfo::UvScale>();
    e.template Draw<&TextureInfo::UvRotation>();
}
} // namespace detail

template<auto... Prefix>
void DrawEditor(MaterialEdit<Prefix...> &e, std::type_identity<TextureInfo>) {
    detail::DrawTextureSlot(e, field::ChainLabel<Prefix...>.c_str(), field::ChainSpecOf<Prefix...>.Help);
    ImGui::Indent();
    detail::DrawTextureRead(e);
    ImGui::Unindent();
}
template<auto... Prefix>
void DrawEditor(MaterialEdit<Prefix...> &e, std::type_identity<TextureChannel>) {
    auto texture = e.template Sub<&TextureChannel::Texture>();
    detail::DrawTextureSlot(texture, field::ChainLabel<Prefix...>.c_str(), field::ChainSpecOf<Prefix...>.Help);
    ImGui::Indent();
    e.template Draw<&TextureChannel::Channel>();
    detail::DrawTextureRead(texture);
    ImGui::Unindent();
}
} // namespace ui
