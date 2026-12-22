// Emit metal-cpp's MetalFX definitions here, in the only file that uses MetalFX.
#define MTLFX_PRIVATE_IMPLEMENTATION

#include "metal/Upscale.h"

#include "metal/Image.h"
#include "metal/MetalCpp.h"

#include <MetalFX/MetalFX.hpp>

#include <algorithm>
#include <ranges>
#include <stdexcept>

namespace mtl {
std::vector<float> Upscaled(const Context &ctx, std::span<const float> texels, Extent2D from, uint32_t scale) {
    auto *device = ctx.Device.get();
    if (!MTLFX::SpatialScalerDescriptor::supportsDevice(device)) return {};
    const Extent2D to{from.Width * scale, from.Height * scale};
    constexpr auto Format = MTL::PixelFormatRGBA16Float;
    // Largest finite 16-bit float
    constexpr float Brightest{65504.f};
    const auto descriptor = NS::TransferPtr(MTLFX::SpatialScalerDescriptor::alloc()->init());
    descriptor->setInputWidth(from.Width);
    descriptor->setInputHeight(from.Height);
    descriptor->setOutputWidth(to.Width);
    descriptor->setOutputHeight(to.Height);
    descriptor->setColorTextureFormat(Format);
    descriptor->setOutputTextureFormat(Format);
    descriptor->setColorProcessingMode(MTLFX::SpatialScalerColorProcessingModeHDR);
    const auto scaler = NS::TransferPtr(descriptor->newSpatialScaler(device));
    if (!scaler) return {};

    // The upscaler writes a private texture, which is copied to a shared one for readback.
    Texture color, enlarged, read;
    try {
        color = CreateTexture2D(ctx, Format, from, scaler->colorTextureUsage(), 1, MTL::StorageModeShared);
        enlarged = CreateTexture2D(ctx, Format, to, scaler->outputTextureUsage(), 1, MTL::StorageModePrivate);
        read = CreateTexture2D(ctx, Format, to, MTL::TextureUsageShaderRead, 1, MTL::StorageModeShared);
    } catch (const std::runtime_error &) {
        return {};
    }
    std::vector<_Float16> halves(texels.size());
    for (size_t i = 0u; i < halves.size(); ++i) halves[i] = _Float16(std::clamp(texels[i], 0.f, Brightest));
    Upload(color, 0, std::as_bytes(std::span{halves}), from.Width * 4u * sizeof(_Float16));

    const auto queue = NS::TransferPtr(device->newCommandQueue());
    auto *commands = queue->commandBuffer();
    scaler->setColorTexture(*color);
    scaler->setOutputTexture(*enlarged);
    scaler->encodeToCommandBuffer(commands);
    commands->commit();
    commands->waitUntilCompleted();
    if (commands->status() != MTL::CommandBufferStatusCompleted || !CopyTextureRegion(ctx, enlarged, 0u, 0u, to, read)) return {};

    halves.resize(texels.size() * scale * scale);
    (*read)->getBytes(halves.data(), size_t(to.Width) * 4u * sizeof(_Float16), MTL::Region::Make2D(0, 0, to.Width, to.Height), 0);
    std::vector<float> out(halves.begin(), halves.end());
    const auto resampled = Resampled(texels.subspan(3u) | std::views::stride(4) | std::ranges::to<std::vector>(), from, to);
    for (size_t i = 0u; i < resampled.size(); ++i) out[4u * i + 3u] = resampled[i];
    return out;
}
} // namespace mtl
