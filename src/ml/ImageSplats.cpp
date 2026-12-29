#include "ml/Compiled.h"
#include "ml/Scene.h"

#include "Parallel.h"
#include "gpu/SphericalHarmonics.h"
#include "gpu/SplatAxes.h"
#include "numeric/MatrixMath.h"

namespace ml {
std::optional<SplatSource> ImageSplats(std::span<const float> picture, float aspect, float fov) {
    using numeric::vec3;
    // From MeshEditorML's models/sharp/export.py. The function writes a color as sRGB from 0 to 1 in place of its harmonic.
    struct Splat {
        vec3 Position, Scale;
        numeric::quat Rotation;
        vec3 Harmonic;
        float Opacity;
    };
    constexpr uint32_t Count{2u * 768u * 768u};
    // The function's camera has a focal length of 1 and an image from -1 to 1 on both axes, with y down and z away from the viewer.
    const vec3 metres{.5f, -.5f / aspect, -.5f / (aspect * std::tan(.5f * fov))};
    return Run([&] -> std::optional<SplatSource> {
        const auto values = Floats(FunctionOf("image2splats.mlx")({mx::squeeze(ShownImage(picture, {SplatImageSide, SplatImageSide}), 0)})[0], size_t(Count) * sizeof(Splat) / sizeof(float));
        const auto *seen = reinterpret_cast<const Splat *>(values.data<float>());
        const auto splats = std::make_shared_for_overwrite<Splat[]>(Count);
        ParallelEach(Count, [&](size_t i) {
            const auto &[position, scale, rotation, color, opacity] = seen[i];
            const auto held = ToMat3(Normalize(rotation));
            const auto [columns, lengths] = OrthogonalAxes(held[0] * metres * scale.x, held[1] * metres * scale.y, held[2] * metres * scale.z);
            splats[i] = {
                .Position = position * metres,
                .Scale = lengths,
                .Rotation = ToQuat(numeric::mat3{columns[0], columns[1], columns[2]}),
                .Harmonic = (color - .5f) / HarmonicsAt(0.f, 0.f, 1.f)[0],
                .Opacity = opacity,
            };
        });
        return SplatSource{
            .Count = Count,
            .HarmonicCount = 1u,
            .Position = [splats](uint32_t i) { return splats[i].Position; },
            .Rotation = [splats](uint32_t i) { return splats[i].Rotation; },
            .Scale = [splats](uint32_t i) { return splats[i].Scale; },
            .Opacity = [splats](uint32_t i) { return splats[i].Opacity; },
            .Harmonics = [splats](uint32_t i, std::span<vec3> values) { values[0] = splats[i].Harmonic; },
        };
    },
               SmallCacheBytes);
}
} // namespace ml
