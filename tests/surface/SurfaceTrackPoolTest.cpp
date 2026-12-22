#include "audio/surface/SurfaceModel.h"

#include "RunSuites.h"

using namespace boost::ut;

int main() {
    "shared tracks stay live until both the voice and the published contact release them"_test = [] {
        ModalAudio audio;
        auto &s = Surface(audio);
        const auto count = s.SurfaceTracks.size();
        unsigned builds = 0;
        const auto adopt = [&](uint64_t key) {
            return AdoptSurfaceTrack(s, key, [&] {
                ++builds;
                return std::make_shared<const RoughnessTrack>();
            });
        };
        BeginSurfaceTrackFrame(s);
        for (size_t key = 1; key <= count; ++key) {
            const auto slot = adopt(key);
            expect(slot >= 0 && adopt(key) == slot);
        }
        expect(adopt(count + 1) == -1 && s.SurfaceTracksRefused == 1u);
        BeginSurfaceTrackFrame(s);
        for (size_t key = 1; key <= count; ++key) expect(adopt(key) == int32_t(s.SurfaceTrackSlotByKey.at(key)));
        expect(builds == count);

        // Force every slot to be reused except the one protected by the current reader.
        const auto pinned = s.SurfaceTrackSlotByKey.at(1);
        const auto track = s.SurfaceTracks[pinned].Owned;
        uint64_t next = count + 1;
        const auto refill = [&](bool held) {
            BeginSurfaceTrackFrame(s);
            for (size_t i = 0; i < count - held; ++i) expect(adopt(next++) >= 0);
            expect(adopt(next++) == -1);
            expect(s.SurfaceTrackSlotByKey.size() == count && s.SurfaceTrackSlotByKey.contains(1) == held);
            expect((s.SurfaceTracks[pinned].Owned == track) == held);
        };
        s.VoiceTrackMask.store(1ull << pinned);
        refill(true);
        s.VoiceTrackMask.store(0);
        NextVoiceSet(s).Voices.emplace_back(1, 0).State.Tracks[0].Index = int32_t(pinned);
        PublishVoiceSet(s);
        refill(true);
        for (size_t i = 0; i < s.VoiceSets.size(); ++i) {
            NextVoiceSet(s);
            PublishVoiceSet(s);
        }
        refill(false);
    };
    return RunSuites();
}
