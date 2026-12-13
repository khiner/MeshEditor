#pragma once

#include "metal/Command.h"
#include "metal/Image.h"
#include "metal/Shader.h"

namespace mtl {
// Use one 2D array view per mip on a texture with shader write usage.
struct MipChain {
    std::vector<Texture> Levels;
};

MipChain CreateMipChain(const Texture &);

// Downsample linearly from the previous level.
void RecordMipLevel(ComputeEncoder, const ComputePipeline &, const MipChain &, uint32_t mip);
// Generate lower levels by linear downsampling before subsequent dispatches.
// Preserve HDR means lost by native encoder mip generation.
void RecordMipmaps(ComputeEncoder, const ComputePipeline &, const MipChain &);
} // namespace mtl
