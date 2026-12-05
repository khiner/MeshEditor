#pragma once

#include "render/MaterialTextureSchema.h"

// Preserve declared material inputs even when a viewport disables an extension, and the inputs each debug channel in `debug_channels` shows.
// `debug_channels` holds one bit per DebugChannel.
inline uint32_t MaterialLodAttributes(const PBRMaterial &material, uint32_t debug_channels, bool authored_tangents) {
    const auto shows = [debug_channels](DebugChannel channel) { return ((debug_channels >> uint32_t(channel)) & 1u) != 0u; };
    uint32_t attributes = MeshAttributeBit_Normal | MeshAttributeBit_Color0;
    const auto uv_bit = [](uint32_t set) { return uint32_t(MeshAttributeBit_TexCoord0) << std::min(set, 3u); };
    ForEachTexture(material, [&](const TextureInfo &texture) {
        if (texture.Slot != InvalidSlot) attributes |= uv_bit(texture.TexCoord);
    });
    const bool basis = material.NormalTexture.Slot != InvalidSlot || material.Clearcoat.NormalTexture.Slot != InvalidSlot ||
        material.Anisotropy.Strength > 0.f || shows(DebugChannel::Tangent) || shows(DebugChannel::Bitangent);
    if (basis) {
        // Zero authored tangents derive their frame from the base normal UV set.
        attributes |= uv_bit(material.NormalTexture.TexCoord);
        if (authored_tangents) attributes |= MeshAttributeBit_Tangent;
    }
    if (shows(DebugChannel::TangentW)) attributes |= MeshAttributeBit_Tangent;
    if (shows(DebugChannel::UvCoords0)) attributes |= MeshAttributeBit_TexCoord0;
    if (shows(DebugChannel::UvCoords1)) attributes |= MeshAttributeBit_TexCoord1;
    return attributes;
}
