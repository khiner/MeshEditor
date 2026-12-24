#include "ml/Compiled.h"
#include "ml/Models.h"

namespace ml {
bool ImageMask(std::string_view prompt, std::span<const std::byte> image, std::span<float> mask) {
    // From MeshEditorML's models/sam3/export.py
    constexpr size_t PromptLength{32};
    const auto tokens = ClipTokens("image2mask", prompt, PromptLength);
    if (tokens.empty()) return false;
    return Run([&] {
        auto inputs = TokenRows(tokens, {int(PromptLength)}, tokens.back());
        inputs.insert(inputs.begin(), ByteImage(image, MaskImageSide));
        return Copied(FunctionOf("image2mask.mlx")(inputs)[0], mask);
    },
               MediumCacheBytes);
}
} // namespace ml
