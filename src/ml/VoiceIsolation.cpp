#include "ml/Models.h"

#include "audio/CoreAudioTypes.h"

#include <AudioToolbox/AudioToolbox.h>

#include <ranges>

namespace ml {
namespace {
struct VoiceStream final : EffectStream {
    AudioUnit Unit{};
    const float *In{}; // Input block during a render
    AudioTimeStamp Time{.mSampleTime = 0, .mFlags = kAudioTimeStampSampleTimeValid};

    ~VoiceStream() override {
        if (Unit) AudioComponentInstanceDispose(Unit);
    }

    static OSStatus PullBlock(void *context, AudioUnitRenderActionFlags *, const AudioTimeStamp *, UInt32, UInt32 frames, AudioBufferList *data) {
        const auto &stream = *static_cast<const VoiceStream *>(context);
        auto *out = static_cast<float *>(data->mBuffers[0].mData);
        const auto held = stream.In ? std::min(frames, PedalBlock) : 0u;
        std::copy_n(stream.In, held, out);
        std::fill(out + held, out + frames, 0.f);
        return noErr;
    }
    bool Open(double rate) {
        const AudioComponentDescription description{.componentType = kAudioUnitType_Effect, .componentSubType = kAudioUnitSubType_AUSoundIsolation, .componentManufacturer = kAudioUnitManufacturer_Apple};
        const auto component = AudioComponentFindNext(nullptr, &description);
        if (!component || AudioComponentInstanceNew(component, &Unit) != noErr) return false;
        auto format = FloatAudioFormat(rate);
        format.mFormatFlags |= kAudioFormatFlagIsNonInterleaved;
        const UInt32 block{PedalBlock};
        const AURenderCallbackStruct callback{PullBlock, this};
        const auto set = [&](AudioUnitPropertyID property, AudioUnitScope scope, const auto &value) { return AudioUnitSetProperty(Unit, property, scope, 0, &value, sizeof value) == noErr; };
        if (!set(kAudioUnitProperty_StreamFormat, kAudioUnitScope_Input, format) || !set(kAudioUnitProperty_StreamFormat, kAudioUnitScope_Output, format) ||
            !set(kAudioUnitProperty_MaximumFramesPerSlice, kAudioUnitScope_Global, block) || !set(kAudioUnitProperty_SetRenderCallback, kAudioUnitScope_Input, callback) ||
            AudioUnitInitialize(Unit) != noErr) return false;
        // Render a few blocks now so the unit loads its network here and not on the audio thread.
        std::array<float, PedalBlock> silence{}, out{};
        return std::ranges::all_of(std::views::iota(0u, 8u), [&](uint32_t) { return Run(silence, out); });
    }
    void Set(uint32_t choice, float mix) override {
        AudioUnitSetParameter(Unit, kAUSoundIsolationParam_SoundToIsolate, kAudioUnitScope_Global, 0, AudioUnitParameterValue(choice ? kAUSoundIsolationSoundType_HighQualityVoice : kAUSoundIsolationSoundType_Voice), 0);
        AudioUnitSetParameter(Unit, kAUSoundIsolationParam_WetDryMixPercent, kAudioUnitScope_Global, 0, 100.f * std::clamp(mix, 0.f, 1.f), 0);
    }
    bool Run(std::span<const float, PedalBlock> in, std::span<float, PedalBlock> out) override {
        In = in.data();
        AudioBufferList buffers{.mNumberBuffers = 1, .mBuffers = {{.mNumberChannels = 1, .mDataByteSize = PedalBlock * sizeof(float), .mData = out.data()}}};
        AudioUnitRenderActionFlags flags{};
        const auto status = AudioUnitRender(Unit, &flags, &Time, 0, PedalBlock, &buffers);
        In = nullptr;
        Time.mSampleTime += PedalBlock;
        if (status != noErr) return false;
        // The unit may return its own buffer instead of writing to the one provided.
        if (buffers.mBuffers[0].mData != out.data()) std::copy_n(static_cast<const float *>(buffers.mBuffers[0].mData), PedalBlock, out.data());
        return true;
    }
};
} // namespace

std::shared_ptr<EffectStream> MakeVoiceStream(double rate) {
    auto stream = std::make_shared<VoiceStream>();
    return stream->Open(rate) ? stream : nullptr;
}
} // namespace ml
