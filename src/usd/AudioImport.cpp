#include "usd/AudioImport.h"
#include "usd/Package.h"
#include "usd/Scene.h"

#include "action/Errors.h"
#include "audio/AudioSamples.h"
#include "graph/MaterialImport.h"
#include "project/Assets.h"
#include "state/Registry.h"

#include <format>
#include <map>

namespace usd {
void ImportAudio(state::Registry &r, const Scene &scene, std::span<const state::Entity> objects, graph::MaterialImport &context) {
    // A package member's bytes store as a document asset, and a file is an asset reference.
    std::map<std::string, std::filesystem::path, std::less<>> references;
    const auto reference_of = [&](const std::string &file) -> std::filesystem::path {
        if (const auto found = references.find(file); found != references.end()) return found->second;
        std::filesystem::path reference;
        if (auto member = MapPackageMember(file)) {
            auto *assets = r.Resources.find<project::Assets>();
            auto stored = assets ? assets->Store(InnermostPath(file), member->Bytes) : std::unexpected{std::string{"the document has no asset directory"}};
            if (stored) reference = std::move(*stored);
            else action::Warn(r, std::format("The sound file {} is left out: {}", file, stored.error()));
        } else {
            reference = project::AssetReference(r, file);
        }
        return references.emplace(file, std::move(reference)).first->second;
    };
    for (const auto &sound : scene.Sounds) {
        const auto e = objects[sound.Node];
        if (e == state::Null) continue;
        if (sound.Material) r.emplace_or_replace<AcousticMaterial>(e, *sound.Material);
        if (sound.Surface) {
            auto surface = *sound.Surface;
            if (surface.NormalTexture) surface.NormalTexture->ImageEntity = graph::ImportImage(r, context, sound.SurfaceNormalFile, sound.SurfaceNormalImage).Image;
            r.emplace_or_replace<ContactSurface>(e, std::move(surface));
        }
        if (sound.Modes) r.emplace_or_replace<ModalModes>(e, *sound.Modes);
        if (sound.Mass) r.emplace_or_replace<fastfem::MassProperties>(e, *sound.Mass);
        if (sound.Gain) r.emplace_or_replace<ModalGain>(e, ModalGain{*sound.Gain});
        if (sound.Tuning) r.emplace_or_replace<ModalTuning>(e, *sound.Tuning);
        if (!sound.Samples.empty()) {
            VertexSamples samples;
            for (const auto &[vertex, file] : sound.Samples) {
                if (auto reference = reference_of(file); !reference.empty()) samples.PathByVertex.emplace(vertex, std::move(reference));
            }
            if (!samples.PathByVertex.empty()) r.emplace_or_replace<VertexSamples>(e, std::move(samples));
        }
        if (sound.Model) r.emplace_or_replace<SoundVerticesModel>(e, *sound.Model);
    }
}
} // namespace usd
