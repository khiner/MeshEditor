#pragma once

#include <AudioToolbox/AudioToolbox.h>

inline AudioStreamBasicDescription FloatAudioFormat(double sample_rate, UInt32 channels = 1) {
    return {
        .mSampleRate = sample_rate,
        .mFormatID = kAudioFormatLinearPCM,
        .mFormatFlags = kAudioFormatFlagIsFloat | kAudioFormatFlagIsPacked | kAudioFormatFlagsNativeEndian,
        .mBytesPerPacket = channels * UInt32(sizeof(float)),
        .mFramesPerPacket = 1,
        .mBytesPerFrame = channels * UInt32(sizeof(float)),
        .mChannelsPerFrame = channels,
        .mBitsPerChannel = 8 * sizeof(float),
    };
}
