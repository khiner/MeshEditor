#pragma once

#include "gpu/DebugChannel.h"
#include "gpu/MaterialPattern.h"
#include "render/MaterialTextureSchema.h"

// Sorted names of the attributes a material reads.
using MaterialReads = std::vector<std::string>;

// Graph inputs that orient lobes by the tangent frame.
inline constexpr uint64_t FrameInputs = PbrInputBit(PbrInput::Normal) | PbrInputBit(PbrInput::ClearcoatNormal) | PbrInputBit(PbrInput::AnisotropyStrength) | PbrInputBit(PbrInput::AnisotropyRotation) |
    PbrInputBit(PbrInput::CoatAnisotropy) | DistributionInputs;

inline bool Shows(uint32_t debug_channels, DebugChannel channel) { return ((debug_channels >> uint32_t(channel)) & 1u) != 0u; }
// Return whether shading reads a tangent frame. `graph_frame` marks a graph input that needs one.
inline bool ReadsTangentFrame(const PBRMaterial &m, uint32_t debug_channels, bool graph_frame) {
    return graph_frame || m.NormalTexture.Slot != InvalidSlot || m.Clearcoat.NormalTexture.Slot != InvalidSlot || m.Anisotropy.Strength > 0.f || m.OpenPbr.CoatAnisotropy > 0.f ||
        Shows(debug_channels, DebugChannel::Tangent) || Shows(debug_channels, DebugChannel::Bitangent);
}
// Visit the texture coordinates shading decodes, one per texture and debug channel, as TextureUvs indices.
// Include textures of disabled extensions.
inline void ForEachTextureUv(const PBRMaterial &m, uint32_t debug_channels, bool graph_frame, auto &&visit) {
    ForEachTexture(m, [&](const TextureInfo &texture) {
        if (texture.Slot != InvalidSlot) visit(uint32_t(texture.TexCoord));
    });
    // Without authored tangents the frame follows the normal texture's coordinates.
    if (ReadsTangentFrame(m, debug_channels, graph_frame)) visit(uint32_t(m.NormalTexture.TexCoord));
    if (Shows(debug_channels, DebugChannel::UvCoords0)) visit(0u);
    if (Shows(debug_channels, DebugChannel::UvCoords1)) visit(1u);
}
