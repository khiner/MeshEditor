#include "ml/Models.h"

#import <Accelerate/Accelerate.h>
#import <CoreImage/CoreImage.h>
#import <Vision/Vision.h>

namespace ml {
bool SubjectMask(std::span<const std::byte> rgba, Extent2D extent, std::span<float> mask) {
    const size_t width = extent.Width, height = extent.Height;
    static const auto srgb = CGColorSpaceCreateWithName(kCGColorSpaceSRGB);
    @autoreleasepool {
        auto *bytes = [NSData dataWithBytesNoCopy:const_cast<std::byte *>(rgba.data()) length:rgba.size() freeWhenDone:NO];
        auto *image = [CIImage imageWithBitmapData:bytes bytesPerRow:width * 4u size:CGSizeMake(width, height) format:kCIFormatRGBX8 colorSpace:srgb];
        auto *request = [[VNGenerateForegroundInstanceMaskRequest alloc] init];
        auto *handler = [[VNImageRequestHandler alloc] initWithCIImage:image options:@{}];
        if (![handler performRequests:@[request] error:nil]) return false;
        // An image without a subject has an empty mask.
        std::ranges::fill(mask, 0.f);
        VNInstanceMaskObservation *observation = request.results.firstObject;
        if (!observation) return true;
        CVPixelBufferRef scaled = [observation generateScaledMaskForImageForInstances:observation.allInstances fromRequestHandler:handler error:nil];
        if (!scaled || CVPixelBufferGetWidth(scaled) != width || CVPixelBufferGetHeight(scaled) != height) return false;
        CVPixelBufferLockBaseAddress(scaled, kCVPixelBufferLock_ReadOnly);
        const vImage_Buffer values{CVPixelBufferGetBaseAddress(scaled), height, width, CVPixelBufferGetBytesPerRow(scaled)}, out{mask.data(), height, width, width * sizeof(float)};
        vImageCopyBuffer(&values, &out, sizeof(float), kvImageNoFlags);
        CVPixelBufferUnlockBaseAddress(scaled, kCVPixelBufferLock_ReadOnly);
        return true;
    }
}
} // namespace ml
