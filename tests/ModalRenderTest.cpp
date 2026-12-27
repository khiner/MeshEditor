
#include "ModalRenderFixture.h"
#include "Near.h"
#include "audio/ScenePlayback.h"
#include <boost/ut.hpp>

using namespace boost::ut;

const boost::ut::suite ModalRender = [] {
    "seeking through overlapping strikes matches continuous playback"_test = [] {
        ModalScene scene{3, 24, 2.f, 1, 0.f, SampleRate, 16.f};
        auto schedule = std::make_shared<SceneSchedule>();
        for (const auto [frame, object] : {std::pair{5, 2u}, {51, 2u}, {151, 0u}, {2251, 2u}})
            schedule->Impacts.push_back({frame, state::Entity{object}, ImpactEvent(object, .5f)});
        schedule->Index();
        SceneMix mix{.Schedule = schedule};
        PlaybackClock clock;
        std::vector<float> reference(12000 * OutputChannels);
        SeekScene(mix, scene.Audio, 0, true, false);
        RenderScene(mix, scene.Audio, clock, reference.data(), 12000, SampleRate, 1, 1, false, {});
        expect(Peak(reference) > 0.f);
        for (const bool device : {false, true}) {
            for (const auto frame : {0, 5, 6, 51, 151, 217, 2000, 2251, 9512, 0}) {
                SeekScene(mix, scene.Audio, frame, true, device);
                mix.Transport->Ready.wait(false);
                std::array<float, 256 * OutputChannels> out{};
                RenderScene(mix, scene.Audio, clock, out.data(), 256, SampleRate, 1, 1, device, {});
                expect(std::ranges::equal(out, std::span{reference}.subspan(frame * OutputChannels, out.size()))) << frame << device;
            }
        }
    };

    "excitations superpose linearly"_test = [] {
        const auto render = [](std::span<const ModalEvent> events) {
            ModalScene scene{1, 64, 0.2f, 1};
            for (auto e : events) {
                e.Object = scene.Objects.front();
                EnqueueModalEvent(scene.Audio, e);
            }
            return scene.Render(8, BlockSize);
        };
        const std::array both{ImpactEvent(0, 1.f, 0, 1.f / 300.f), ImpactEvent(0, -0.4f, 1, 1.f / 90.f)};
        const auto a = render(std::span{both}.first(1)), b = render(std::span{both}.last(1)), together = render(both);
        std::vector<float> sum(a.size());
        for (size_t i = 0; i < a.size(); ++i) sum[i] = a[i] + b[i];
        expect(Peak(a) > 0._f);
        expect(Peak(b) > 0._f);
        expect(MaxDifference(together, sum) <= Peak(together) * 1e-5) << MaxDifference(together, sum);
    };

    "a strike does not depend on how many threads share it"_test = [] {
        const auto render = [](uint32_t renderers) {
            ModalScene scene{16, 64, 0.2f, renderers};
            for (const auto o : scene.Objects) EnqueueModalEvent(scene.Audio, ImpactEvent(o, 1.f));
            return scene.Render(32, BlockSize);
        };
        const auto single = render(1), split = render(4);
        expect(Peak(single) > 0.f);
        expect(MaxDifference(single, split) < Peak(single) * 1e-5f);
    };

    "a strike delivers its whole impulse at any contact time"_test = [] {
        for (const float contact_samples : {0.3f, 0.6f, 0.96f, 1.f, 1.5f, 1.97f, 2.f, 2.5f, 3.3f, 4.8f, 8.4f, 12.f, 16.5f, 20.f, 137.3f}) {
            ModalScene scene{1, 8, 0.2f, 1};
            EnqueueModalEvent(scene.Audio, ImpactEvent(scene.Objects.front(), 1.f, 0, 1.f / contact_samples));
            std::vector<float> out(256, 0.f);
            RenderModal(scene.Audio, out.data(), uint32_t(out.size()));
            double delivered = 0;
            for (const float force : scene.Audio.ForceScratch) delivered += force;
            expect(Near(delivered, 1.0, 1e-5)) << contact_samples << delivered;
        }
    };

    // Oversampling must preserve the physical peak of the rigid recoil click.
    "the acceleration-noise click does not depend on the output sample rate"_test = [] {
        constexpr double Tau{5e-4}; // Seconds independent of sample rate
        constexpr double Radius{0.05}, Volume{4.0 / 3.0 * std::numbers::pi * Radius * Radius * Radius}, Mass{1.0}, Impulse{0.5};
        const auto peak_at = [](float rate) {
            ModalScene scene{1, 64, 0.2f, 1, 0.f, rate};
            const auto step = float(1.0 / (Tau * double(rate)));
            const auto click = RecoilClickFilter(Radius, Volume, Mass, rate);
            // Apply zero modal impulse to isolate the click.
            EnqueueModalEvent(scene.Audio, {.Object = scene.Objects.front(), .PulseStep = step, .AccelAmp = float(Impulse) * rate, .ClickB0 = click.B0, .ClickA1 = click.A1, .ClickA2 = click.A2});
            const auto blocks = uint32_t(std::ceil(4 * Tau * double(rate) / BlockSize));
            return Peak(scene.Render(blocks, BlockSize));
        };
        const auto slow = peak_at(SampleRate), fast = peak_at(2 * SampleRate);
        expect(slow > 0._f);
        expect(Near(double(fast) / double(slow), 1.0, 2e-2)) << slow << fast;
    };
};
