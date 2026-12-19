#pragma once

#include "gpu/MaterialPattern.h"
#include "gpu/PBRMaterial.h"

inline void VisitSurfaceField(PbrInput input, auto &&visit) {
    using M = PBRMaterial;
    switch (input) {
#define SURFACE_INPUT(id, shape, gltf, open, usd, ...) \
    case PbrInput::id: return visit.template operator()<PbrInput::id, __VA_ARGS__>();
        SURFACE_INPUTS(SURFACE_INPUT)
#undef SURFACE_INPUT
        case PbrInput::Count: std::unreachable();
    }
}

// Expose RGB and opacity separately while keeping one editable RGBA field.
// Packed anisotropy is decoded as a pair, outside the ordinary scalar texture path.
template<class M> void VisitSurfaceValue(M &material, PbrInput input, auto &&visit) {
    const auto field = [&]<PbrInput Id, auto Value, auto Texture = nullptr, auto... Parent>() {
        if constexpr (Value != nullptr) {
            auto &value = field::Get<Parent..., Value>(material);
            if constexpr (Id == PbrInput::Alpha) visit(value.w, &field::Get<Parent..., Texture>(material));
            else if constexpr (Id == PbrInput::BaseColor) {
                vec3 rgb{value};
                visit(rgb, &field::Get<Parent..., Texture>(material));
                if constexpr (!std::is_const_v<M>) value = vec4{rgb, value.w};
            } else if constexpr (Texture == nullptr || Id == PbrInput::AnisotropyStrength) {
                using Image = std::conditional_t<std::same_as<field::Type<Value>, float>, TextureChannel, TextureInfo>;
                visit(value, static_cast<Image *>(nullptr));
            } else visit(value, &field::Get<Parent..., Texture>(material));
        }
    };
    VisitSurfaceField(input, field);
}
