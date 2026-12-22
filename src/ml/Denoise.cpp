#include "ml/Models.h"

#include <ranges>

namespace ml {
namespace {
constexpr int DefaultDevice{0}, NoError{0}, Float3{3}, WorkMegabytes{256};

struct Library {
    void *(*NewDevice)(int);
    void (*CommitDevice)(void *);
    int (*GetDeviceError)(void *, const char **);
    void *(*NewBuffer)(void *, size_t);
    void (*WriteBuffer)(void *, size_t, size_t, const void *);
    void (*ReadBuffer)(void *, size_t, size_t, void *);
    void (*ReleaseBuffer)(void *);
    void *(*NewFilter)(void *, const char *);
    void (*SetFilterImage)(void *, const char *, void *, int, size_t, size_t, size_t, size_t, size_t);
    void (*SetFilterBool)(void *, const char *, bool);
    void (*SetFilterInt)(void *, const char *, int);
    void (*CommitFilter)(void *);
    void (*ExecuteFilter)(void *);
    void (*ReleaseFilter)(void *);
    void *Device;
};
// The default device selects the GPU when available.
const std::optional<Library> &Loaded() {
    static const auto library = [] {
        auto found = LoadLibrary<Library>(ModelsFolder() / "image-denoise.oidn" / "libOpenImageDenoise.dylib", {"oidnNewDevice", "oidnCommitDevice", "oidnGetDeviceError", "oidnNewBuffer", "oidnWriteBuffer", "oidnReadBuffer", "oidnReleaseBuffer", "oidnNewFilter", "oidnSetFilterImage", "oidnSetFilterBool", "oidnSetFilterInt", "oidnCommitFilter", "oidnExecuteFilter", "oidnReleaseFilter"});
        if (found) {
            found->Device = found->NewDevice(DefaultDevice);
            found->CommitDevice(found->Device);
        }
        return found;
    }();
    return library;
}
} // namespace

bool DenoiseImage(std::span<const float> color, Extent2D extent, std::span<const float> albedo, std::span<const float> normal, std::span<float> denoised) {
    const auto &library = Loaded();
    if (!library) return false;
    // Reuse the filter for the same extent and guides: a new filter's first run takes about ten times as long.
    // Not thread-safe: the cook calls this from one thread.
    static struct {
        Extent2D Size{};
        void *Filter{};
        std::array<void *, 4> Images{};
    } kept;
    constexpr std::array Names{"color", "albedo", "normal", "output"};
    constexpr size_t Texel{4u * sizeof(float)};
    // Initialize the output with the color to keep its fourth float.
    const std::array texels{color, albedo, normal, color};
    const auto images = std::views::iota(size_t{0u}, Names.size());
    if (kept.Size != extent || !std::ranges::all_of(images, [&](size_t i) { return texels[i].empty() == !kept.Images[i]; })) {
        if (kept.Filter) library->ReleaseFilter(kept.Filter);
        for (auto *image : kept.Images) {
            if (image) library->ReleaseBuffer(image);
        }
        kept = {extent, library->NewFilter(library->Device, "RT")};
        for (const auto i : images) {
            if (texels[i].empty()) continue;
            kept.Images[i] = library->NewBuffer(library->Device, color.size_bytes());
            library->SetFilterImage(kept.Filter, Names[i], kept.Images[i], Float3, extent.Width, extent.Height, 0u, Texel, Texel * extent.Width);
        }
        library->SetFilterBool(kept.Filter, "hdr", true);
        // The filter works in tiles past this limit: 0.6 GB less memory for 1920 by 1080, with the same result.
        library->SetFilterInt(kept.Filter, "maxMemoryMB", WorkMegabytes);
        library->CommitFilter(kept.Filter);
    }
    for (const auto i : images) {
        if (kept.Images[i]) library->WriteBuffer(kept.Images[i], 0u, texels[i].size_bytes(), texels[i].data());
    }
    library->ExecuteFilter(kept.Filter);
    if (library->GetDeviceError(library->Device, nullptr) != NoError) return false;
    library->ReadBuffer(kept.Images[3], 0u, denoised.size_bytes(), denoised.data());
    return true;
}
} // namespace ml
