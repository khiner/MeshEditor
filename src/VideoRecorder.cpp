#include "VideoRecorder.h"

#include "audio/WavWriter.h"
#include "gpu/VideoYuvPushConstants.h"
#include "metal/AutoreleaseScope.h"
#include "metal/PassChain.h"
#include "metal/Shader.h"

extern "C" {
#include <libavcodec/avcodec.h>
#include <libavformat/avformat.h>
#include <libavutil/opt.h>
}

#include <print>

namespace {
// Preserve recording failures until the process reports its exit status.
bool RecordingFailed{false};

// Records a recording failure and prints it after the prefix that marks every recording failure in a log.
template<typename... Args> void Fail(std::format_string<Args...> format, Args &&...args) {
    RecordingFailed = true;
    std::println(stderr, "VideoRecorder failed: {}", std::format(format, std::forward<Args>(args)...));
}

// Decode the subprocess exit status and return -1 for termination by a signal.
int ExitCode(int wait_status) { return WIFEXITED(wait_status) ? WEXITSTATUS(wait_status) : -1; }

std::string AvError(int error) {
    char message[AV_ERROR_MAX_STRING_SIZE]{};
    av_strerror(error, message, sizeof(message));
    return message;
}
} // namespace

// The encoder and the MP4 muxer of a video stream.
struct VideoRecorder::Encoder {
    AVFormatContext *Format{};
    AVCodecContext *Codec{};
    AVStream *Stream{};
    AVFrame *Frame{av_frame_alloc()};
    AVPacket *Packet{av_packet_alloc()};

    ~Encoder() {
        av_packet_free(&Packet);
        av_frame_free(&Frame);
        avcodec_free_context(&Codec);
        if (Format) {
            avio_closep(&Format->pb);
            avformat_free_context(Format);
        }
    }

    // Opens full-chroma H.264 at CRF 10, which preserves edge and aliasing detail in deterministic captures.
    // The options and stream metadata are the ones `ffmpeg -c:v libx264 -preset veryfast -crf 10 -x264-params keyint=infinite:threads=8 -bitexact` sets.
    std::string Open(const std::filesystem::path &path, mtl::Extent2D extent, int fps) {
        av_log_set_level(AV_LOG_WARNING);
        if (const int error = avformat_alloc_output_context2(&Format, nullptr, nullptr, path.c_str()); error < 0) return AvError(error);
        Format->flags |= AVFMT_FLAG_BITEXACT;
        const auto *codec = avcodec_find_encoder_by_name("libx264");
        if (!codec) return "libavcodec has no libx264 encoder";
        Codec = avcodec_alloc_context3(codec);
        Codec->width = int(extent.Width);
        Codec->height = int(extent.Height);
        Codec->pix_fmt = AV_PIX_FMT_YUV444P;
        Codec->time_base = {1, fps};
        Codec->framerate = {fps, 1};
        Codec->flags |= AV_CODEC_FLAG_BITEXACT;
        if (Format->oformat->flags & AVFMT_GLOBALHEADER) Codec->flags |= AV_CODEC_FLAG_GLOBAL_HEADER;
        av_opt_set(Codec->priv_data, "preset", "veryfast", 0);
        av_opt_set(Codec->priv_data, "crf", "10", 0);
        av_opt_set(Codec->priv_data, "x264-params", "keyint=infinite:threads=8", 0);
        if (const int error = avcodec_open2(Codec, codec, nullptr); error < 0) return AvError(error);
        Stream = avformat_new_stream(Format, nullptr);
        if (const int error = avcodec_parameters_from_context(Stream->codecpar, Codec); error < 0) return AvError(error);
        Stream->time_base = Codec->time_base;
        Stream->avg_frame_rate = Codec->framerate;
        av_dict_set(&Stream->metadata, "encoder", "Lavc libx264", 0);
        if (const int error = avio_open(&Format->pb, path.c_str(), AVIO_FLAG_WRITE); error < 0) return AvError(error);
        if (const int error = avformat_write_header(Format, nullptr); error < 0) return AvError(error);
        Frame->format = Codec->pix_fmt;
        Frame->width = Codec->width;
        Frame->height = Codec->height;
        return {};
    }

    // Encodes the frame, or flushes the encoder at null, and muxes every packet the encoder returns.
    std::string Encode(const AVFrame *frame) {
        if (const int error = avcodec_send_frame(Codec, frame); error < 0) return AvError(error);
        for (;;) {
            const int received = avcodec_receive_packet(Codec, Packet);
            if (received == AVERROR(EAGAIN) || received == AVERROR_EOF) return {};
            if (received < 0) return AvError(received);
            av_packet_rescale_ts(Packet, Codec->time_base, Stream->time_base);
            Packet->stream_index = Stream->index;
            if (const int error = av_interleaved_write_frame(Format, Packet); error < 0) return AvError(error);
        }
    }

    std::string Finish() {
        if (auto error = Encode(nullptr); !error.empty()) return error;
        const int error = av_write_trailer(Format);
        return error < 0 ? AvError(error) : std::string{};
    }
};

VideoRecorder::VideoRecorder(
    const mtl::Context &ctx, const mtl::ComputePipeline &yuv,
    const std::filesystem::path &output_path, uint32_t x, uint32_t y, mtl::Extent2D extent, int fps,
    uint32_t audio_sample_rate
) : Ctx{&ctx}, Yuv{&yuv}, OffsetX{x}, OffsetY{y}, Ex{extent}, FinalPath{output_path} {
    if (output_path.extension() == ".wav") {
        if (audio_sample_rate == 0) {
            Fail("{} needs audio, so nothing records.", output_path.string());
            return;
        }
        Wav = std::make_unique<WavWriter>(output_path, audio_sample_rate);
        if (!Wav->IsOpen()) {
            Wav.reset();
            Fail("could not open {}, so nothing records.", output_path.string());
            return;
        }
        std::println("VideoRecorder: audio only @ {} Hz -> {}", audio_sample_rate, output_path.string());
        return;
    }
    if (extent.Width == 0 || extent.Height == 0) {
        Fail("the viewport extent is zero, so nothing records.");
        return;
    }
    if (audio_sample_rate > 0 && std::system("command -v ffmpeg >/dev/null 2>&1") != 0) {
        Fail("'ffmpeg' is not on PATH to mux the audio, so nothing records.");
        return;
    }

    Planes = mtl::ResidentBuffer{ctx, 3u * uint64_t(extent.Width) * extent.Height};

    // Encode video with audio to a sidecar because muxing requires a completed video stream.
    auto video_path = output_path;
    if (audio_sample_rate > 0) {
        VideoPath = std::filesystem::path{output_path}.replace_extension(".video.mp4");
        AudioPath = std::filesystem::path{output_path}.replace_extension(".audio.wav");
        video_path = VideoPath;
        Wav = std::make_unique<WavWriter>(AudioPath, audio_sample_rate);
        if (!Wav->IsOpen()) {
            Wav.reset();
            Fail("could not open {}, so the video records without audio.", AudioPath.string());
        }
    }

    std::println("VideoRecorder: {}x{} @ {}fps{} -> {}", extent.Width, extent.Height, fps, Wav ? " with audio" : "", output_path.string());
    Video = std::make_unique<Encoder>();
    if (const auto error = Video->Open(video_path, extent, fps); !error.empty()) {
        Fail("could not open the encoder for {}: {}", video_path.string(), error);
        Video.reset();
    }
}

VideoRecorder::~VideoRecorder() { Stop(); }

bool VideoRecorder::AnyFailed() { return RecordingFailed; }

void VideoRecorder::Stop() {
    if (!Video) {
        if (Wav) std::println("VideoRecorder: wrote {} audio frames to {}", Wav->FramesWritten(), FinalPath.string());
        Wav.reset();
        return;
    }

    if (const auto error = Video->Finish(); !error.empty()) Fail("encoding {} failed: {}", VideoPath.empty() ? FinalPath.string() : VideoPath.string(), error);
    Video.reset();
    std::println("VideoRecorder: wrote {} frames", FrameCount);
    if (!Wav) return;

    // Specify mono layout because ffmpeg logs a heap address when inferring an unstated mono layout.
    Wav.reset();
    const auto mux = std::format(
        "ffmpeg -y -loglevel warning -i \"{}\" -ch_layout mono -i \"{}\" "
        "-c:v copy -c:a aac -b:a 192k -shortest \"{}\"",
        VideoPath.string(), AudioPath.string(), FinalPath.string()
    );
    // Preserve both sidecars after a failed mux for recovery and diagnosis.
    if (const int mux_status = ExitCode(std::system(mux.c_str())); mux_status != 0) {
        Fail("ffmpeg exited {} muxing audio into {}, which keeps {} and {}.", mux_status, FinalPath.string(), VideoPath.string(), AudioPath.string());
        return;
    }
    std::println("VideoRecorder: muxed audio into {}", FinalPath.string());
    std::error_code ec;
    std::filesystem::remove(VideoPath, ec);
    std::filesystem::remove(AudioPath, ec);
}

void VideoRecorder::CaptureAudio(std::span<const float> frames) {
    if (!Wav || Wav->Write(frames)) return;
    Fail("the wav write to {} failed, which stops the recording.", (Video ? AudioPath : FinalPath).string());
    Wav.reset();
}

void VideoRecorder::CaptureFrame(const mtl::Texture &texture) {
    // Count audio-only frames for pacing and duration accounting.
    if (!Video) {
        if (Wav) ++FrameCount;
        return;
    }

    const mtl::AutoreleaseScope pool;
    auto command = Ctx->Begin();
    {
        mtl::PassChain chain{command};
        const auto compute = chain.BeginCompute("VideoYuv");
        Yuv->Bind(compute);
        compute.Cmd->SetTexture(*texture, 0);
        compute.Cmd->SetBuffer(*Planes, 0, 0);
        compute.Cmd->SetBytes(VideoYuvPushConstants{.OriginX = OffsetX, .OriginY = OffsetY, .Width = Ex.Width, .Height = Ex.Height}, 1);
        compute->dispatchThreads(MTL::Size(Ex.Width, Ex.Height, 1), MTL::Size(16, 16, 1));
    }
    if (const auto completion = Ctx->Run(std::move(command)); !completion.Error.empty()) {
        Fail("the frame conversion failed, which stops the recording: {}", completion.Error);
        Stop();
        return;
    }

    auto &frame = *Video->Frame;
    const uint64_t plane = uint64_t(Ex.Width) * Ex.Height;
    for (uint32_t p = 0; p < 3u; ++p) {
        frame.data[p] = reinterpret_cast<uint8_t *>(Planes.Contents().data()) + p * plane;
        frame.linesize[p] = int(Ex.Width);
    }
    frame.pts = int64_t(FrameCount);
    if (const auto error = Video->Encode(&frame); !error.empty()) {
        Fail("encoding a frame failed, which stops the recording: {}", error);
        Stop();
        return;
    }
    ++FrameCount;
}
