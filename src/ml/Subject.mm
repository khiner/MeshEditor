#include "ml/Models.h"
#include "numeric/VectorMath.h"

#import <Accelerate/Accelerate.h>
#import <CoreImage/CoreImage.h>
#import <Vision/Vision.h>

namespace ml {
namespace {
VNImageRequestHandler *HandlerOf(std::span<const std::byte> rgba, Extent2D extent) {
    static const auto srgb = CGColorSpaceCreateWithName(kCGColorSpaceSRGB);
    auto *bytes = [NSData dataWithBytesNoCopy:const_cast<std::byte *>(rgba.data()) length:rgba.size() freeWhenDone:NO];
    auto *image = [CIImage imageWithBitmapData:bytes bytesPerRow:size_t(extent.Width) * 4u size:CGSizeMake(extent.Width, extent.Height) format:kCIFormatRGBX8 colorSpace:srgb];
    return [[VNImageRequestHandler alloc] initWithCIImage:image options:@{}];
}
} // namespace

bool SubjectMask(std::span<const std::byte> rgba, Extent2D extent, std::span<float> mask) {
    const size_t width = extent.Width, height = extent.Height;
    @autoreleasepool {
        auto *request = [[VNGenerateForegroundInstanceMaskRequest alloc] init];
        auto *handler = HandlerOf(rgba, extent);
        if (![handler performRequests:@[ request ] error:nil]) return false;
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

std::vector<numeric::vec4> PeopleBoxes(std::span<const std::byte> rgba, Extent2D extent) {
    std::vector<numeric::vec4> boxes;
    @autoreleasepool {
        auto *request = [[VNDetectHumanRectanglesRequest alloc] init];
        request.upperBodyOnly = NO;
        if (![HandlerOf(rgba, extent) performRequests:@[ request ] error:nil]) return {};
        for (VNHumanObservation *person in request.results) {
            // From 0 to 1, upward from the bottom
            const auto box = person.boundingBox;
            boxes.push_back(numeric::vec4{CGRectGetMinX(box), 1. - CGRectGetMaxY(box), CGRectGetMaxX(box), 1. - CGRectGetMinY(box)} * numeric::vec4{extent.Width, extent.Height, extent.Width, extent.Height});
        }
    }
    return boxes;
}
} // namespace ml
