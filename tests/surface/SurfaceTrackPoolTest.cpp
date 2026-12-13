#include "audio/surface/SurfaceModel.h"

#include "RunSuites.h"

using namespace boost::ut;

namespace {
std::shared_ptr<const RoughnessTrack> TrackWith(float spacing) {
    return std::make_shared<const RoughnessTrack>(RoughnessTrack{.Heights = std::vector<float>(4, 0.f), .Sum = std::vector<float>(5, 0.f), .Spacing = spacing});
}

size_t FilledSlots(const ModalAudio &m) {
    return size_t(std::ranges::count_if(Surface(m).SurfaceTracks, [](const auto &slot) { return bool(slot.Owned); }));
}

void FillPool(ModalAudio &m) {
    for (uint64_t key = 1; key <= SurfaceAudioState::MaxSurfaceTracks; ++key) {
        expect(AdoptSurfaceTrack(Surface(m), key, [key] { return TrackWith(float(key)); }) >= 0);
    }
    expect(FilledSlots(m) == size_t(SurfaceAudioState::MaxSurfaceTracks));
}

void PublishContactOn(ModalAudio &m, int32_t slot) {
    auto &set = NextVoiceSet(Surface(m));
    set.Voices.emplace_back(1, 0).State.Tracks[0].Index = slot;
    PublishVoiceSet(Surface(m));
}

void PublishNothing(ModalAudio &m) {
    for (size_t i = 0; i < Surface(m).VoiceSets.size(); ++i) {
        NextVoiceSet(Surface(m));
        PublishVoiceSet(Surface(m));
    }
}

// Fill the pool and verify that pin protects its slot through a frame of new adoptions.
void ExpectPinnedSlotSurvives(auto &&pin) {
    ModalAudio m;
    BeginSurfaceTrackFrame(Surface(m));
    FillPool(m);
    const auto pinned = Surface(m).SurfaceTrackSlotByKey.at(1);
    const auto *pinned_track = Surface(m).SurfaceTracks[pinned].Owned.get();

    pin(m, pinned);
    BeginSurfaceTrackFrame(Surface(m));
    for (uint64_t key = 100; key < 100 + SurfaceAudioState::MaxSurfaceTracks; ++key) {
        AdoptSurfaceTrack(Surface(m), key, [key] { return TrackWith(float(key)); });
    }
    expect(Surface(m).SurfaceTracks[pinned].Owned.get() == pinned_track);
    expect(Surface(m).SurfaceTracks[pinned].Key == 1u);
}
} // namespace
int main() {
    "surfaces with the same finish share one track"_test = [] {
        ModalAudio m;
        BeginSurfaceTrackFrame(Surface(m));
        int builds = 0;
        const auto make = [&builds] {
            ++builds;
            return TrackWith(1.f);
        };
        const auto first = AdoptSurfaceTrack(Surface(m), 7, make);
        for (int i = 0; i < 8; ++i) expect(AdoptSurfaceTrack(Surface(m), 7, make) == first);
        expect(builds == 1);
        expect(FilledSlots(m) == 1u);
    };

    "a track outlives the frame that asked for it"_test = [] {
        ModalAudio m;
        int builds = 0;
        const auto make = [&builds] {
            ++builds;
            return TrackWith(1.f);
        };
        BeginSurfaceTrackFrame(Surface(m));
        const auto first = AdoptSurfaceTrack(Surface(m), 7, make);
        BeginSurfaceTrackFrame(Surface(m));
        BeginSurfaceTrackFrame(Surface(m));
        expect(AdoptSurfaceTrack(Surface(m), 7, make) == first);
        expect(builds == 1);
    };

    "a full pool gives up a slot nothing is reading"_test = [] {
        ModalAudio m;
        BeginSurfaceTrackFrame(Surface(m));
        FillPool(m);

        expect(AdoptSurfaceTrack(Surface(m), 999, [] { return TrackWith(9.f); }) == -1);
        expect(Surface(m).SurfaceTracksRefused == 1u);

        // A slot becomes reusable after the frame if no voice references it.
        BeginSurfaceTrackFrame(Surface(m));
        expect(AdoptSurfaceTrack(Surface(m), 999, [] { return TrackWith(9.f); }) >= 0);
        expect(FilledSlots(m) == size_t(SurfaceAudioState::MaxSurfaceTracks));
        expect(Surface(m).SurfaceTrackSlotByKey.size() == size_t(SurfaceAudioState::MaxSurfaceTracks));
        expect(!Surface(m).SurfaceTrackSlotByKey.contains(1));
    };

    "a slot a voice is reading is never taken"_test = [] {
        ExpectPinnedSlotSurvives([](ModalAudio &m, uint32_t slot) { Surface(m).VoiceTrackMask.store(1ull << slot); });
    };

    "a slot a published contact names is never taken"_test = [] {
        // Protect published slots before the audio thread adopts the set and reports any voices.
        ExpectPinnedSlotSurvives([](ModalAudio &m, uint32_t slot) { PublishContactOn(m, int32_t(slot)); });
    };

    "a contact that stops being published stops pinning its slot"_test = [] {
        ModalAudio m;
        BeginSurfaceTrackFrame(Surface(m));
        FillPool(m);
        const auto pinned = Surface(m).SurfaceTrackSlotByKey.at(1);

        PublishContactOn(m, int32_t(pinned));
        // Allow reuse after the audio thread reports the voice ended and the published set expires.
        Surface(m).VoiceTrackMask.store(0);
        PublishNothing(m);
        BeginSurfaceTrackFrame(Surface(m));
        expect(AdoptSurfaceTrack(Surface(m), 999, [] { return TrackWith(9.f); }) >= 0);
        expect(!Surface(m).SurfaceTrackSlotByKey.contains(1));
    };

    return RunSuites();
}
