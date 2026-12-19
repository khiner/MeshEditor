#pragma once

#include "render/MaterialTextureSchema.h"

// Preserve declared inputs even for disabled extensions and include inputs required by debug_channels, one bit per DebugChannel.
inline uint32_t MaterialLodAttributes(const PBRMaterial &material, uint32_t debug_channels, bool authored_tangents, bool graph_frame) {
    const auto shows = [debug_channels](DebugChannel channel) { return ((debug_channels >> uint32_t(channel)) & 1u) != 0u; };
    uint32_t attributes = MeshAttributeBit_Normal | MeshAttributeBit_Color0;
    const auto uv_bit = [](uint32_t set) { return uint32_t(MeshAttributeBit_TexCoord0) << std::min(set, 3u); };
    ForEachTexture(material, [&](const TextureInfo &texture) {
        if (texture.Slot != InvalidSlot) attributes |= uv_bit(texture.TexCoord);
    });
    const bool basis = graph_frame || material.NormalTexture.Slot != InvalidSlot || material.Clearcoat.NormalTexture.Slot != InvalidSlot ||
        material.Anisotropy.Strength > 0.f || material.OpenPbr.CoatAnisotropy > 0.f || shows(DebugChannel::Tangent) || shows(DebugChannel::Bitangent);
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
