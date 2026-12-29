#pragma once

#include "image/ImageDecode.h"

inline constexpr const char *VideoFileExtensions{"mp4;mov;m4v;3gp"};

// Decode part of a video at a steady rate, as it is meant to be shown: upright, with square texels, in the colors of Rec. 709.
struct VideoReader {
    // Seconds from the video's start
    VideoReader(const std::filesystem::path &, double start, double seconds, double rate);
    ~VideoReader();

    // Write the next picture, and return the count of frames that show it, which is zero past the end of the part or video, or on failure.
    // Pass the same image to each call to reuse its memory.
    uint32_t Next(DecodedImage &);

private:
    struct Decoder;
    std::unique_ptr<Decoder> Video;
};
