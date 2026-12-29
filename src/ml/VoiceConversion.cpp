#include "ml/Compiled.h"
#include "ml/LastRead.h"
#include "ml/Models.h"

#include <numbers>
#include <ranges>

namespace ml {
namespace {
// From MeshEditorML's models/miocodec/native.py: the traced sizes in tokens of 40 ms, and a token's samples at HearingRate and at VoiceRate
constexpr size_t Tokens[]{256, 768}, Heard{640}, Spoken{1764};
constexpr size_t Window{Tokens[1]}, Overlap{128};

std::vector<mx::array> Read(std::span<const float> samples) {
    const size_t count = (samples.size() + Heard - 1u) / Heard;
    return FunctionOf("speech-convert.read.mlx")({Padded(samples, *std::ranges::lower_bound(Tokens, count) * Heard), mx::array(int(count))});
}

// The mean over the clip's windows by their energy, which leaves silence out. Empty for a silent clip.
std::vector<float> VoiceOf(std::span<const float> samples) {
    std::vector<float> voice;
    double total{};
    for (size_t start = 0u; start < samples.size(); start += Window * Heard) {
        const auto window = Part(samples, start, Window * Heard);
        const double energy = Energy(window);
        if (energy == 0.) continue;
        const auto part = Run([&] { return Values(Read(window)[1]); }, SmallCacheBytes);
        if (part.empty()) return {};
        voice.resize(part.size());
        for (size_t i = 0u; i < part.size(); ++i) voice[i] += float(energy) * part[i];
        total += energy;
    }
    for (auto &value : voice) value /= float(total);
    return voice;
}

// Root mean square level about each token, over 0.3 seconds, from the tokens' mean squares
std::vector<float> Levels(std::span<const double> energies) {
    constexpr int Reach{3};
    std::vector<float> levels;
    for (int i = 0; i < int(energies.size()); ++i) {
        double sum{}, weights{};
        for (int at = std::max(i - Reach, 0); at <= std::min(i + Reach, int(energies.size()) - 1); ++at) {
            const double weight = 1. + std::cos(std::numbers::pi * (at - i) / (Reach + 1));
            sum += weight * energies[size_t(at)];
            weights += weight;
        }
        levels.push_back(float(std::sqrt(sum / weights)));
    }
    return levels;
}
// The model speaks at one loudness whatever its input's, and sometimes in long silences. Scale a window to the level of its speech, and lower it wherever it is louder.
void FollowLevel(std::span<const float> speech, std::span<float> spoken) {
    const auto heard = Energies(speech, Heard), said = Energies(spoken, Spoken);
    const auto wanted = Levels(heard), made = Levels(said);
    const auto total = [](std::span<const double> energies) { return std::reduce(energies.begin(), energies.end()); };
    const float gain = float(std::sqrt(total(heard) / std::max(total(said), 1e-12)));
    std::vector<float> gains;
    for (size_t i = 0u; i < wanted.size(); ++i) gains.push_back(std::min(gain, wanted[i] / std::max(made[i], 1e-6f)));
    // In straight lines from the middle of a token to the next one's
    for (size_t i = 0u; i < spoken.size(); ++i) {
        const float at = std::clamp((float(i) + .5f) / float(Spoken) - .5f, 0.f, float(gains.size() - 1u));
        const auto before = size_t(at);
        spoken[i] *= gains[before] + (gains[std::min(before + 1u, gains.size() - 1u)] - gains[before]) * (at - float(before));
    }
}
} // namespace

std::vector<float> ConvertVoice(std::span<const float> speech, std::span<const float> voice) {
    static_assert(Spoken * HearingRate == Heard * VoiceRate);
    constexpr size_t Fade{VoiceRate / 100u};
    const auto style = LastRead(voice, [&] { return VoiceOf(voice); });
    if (speech.empty() || style.empty()) return {};
    std::vector<float> converted;
    for (size_t start = 0u; start == 0u || start + Overlap * Heard < speech.size(); start += (Window - Overlap) * Heard) {
        const auto window = Part(speech, start, Window * Heard);
        auto part = Run([&] {
            const auto read = Read(window);
            const size_t count = (window.size() + Heard - 1u) / Heard;
            auto spoken = Values(FunctionOf("speech-convert.speak.mlx")({read[0], mx::array(int(count)), View<float>(style, {1, int(style.size())})})[0]);
            spoken.resize(count * Spoken);
            return spoken;
        },
                        SmallCacheBytes);
        if (part.empty()) return {};
        FollowLevel(window, part);
        if (start == 0u) {
            converted = std::move(part);
            continue;
        }
        // Join at the quietest time of the overlap's middle half.
        const size_t join = std::ranges::min(std::views::iota(Overlap / 4u, Overlap * 3u / 4u), {}, [&](size_t token) { return Energy(window.subspan((token - 1u) * Heard, 2u * Heard)); });
        const size_t from = join * Spoken - Fade;
        converted.resize(start / Heard * Spoken + from + 2u * Fade);
        const auto faded = std::span{converted}.last(2u * Fade);
        for (size_t i = 0u; i < faded.size(); ++i) faded[i] = std::lerp(faded[i], part[from + i], .5f - .5f * std::cos(std::numbers::pi_v<float> * (float(i) + .5f) / float(2u * Fade)));
        converted.append_range(part | std::views::drop(from + 2u * Fade));
    }
    converted.resize(speech.size() * VoiceRate / HearingRate);
    return converted;
}
} // namespace ml
