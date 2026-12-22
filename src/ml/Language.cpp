#include "ml/Models.h"

#include "File.h"

#include <ggml-backend.h>
#include <llama-cpp.h>
#include <mtmd-helper.h>
#include <mtmd.h>
#include <whisper.h>

#include <cstdlib>
#include <map>
#include <mutex>

namespace ml {
namespace {
std::string Trimmed(std::string_view text) {
    const auto first = text.find_first_not_of(" \n\t"), last = text.find_last_not_of(" \n\t");
    return first == std::string_view::npos ? std::string{} : std::string{text.substr(first, last - first + 1u)};
}
using Clock = std::chrono::steady_clock;
constexpr uint32_t AnswerTokens{256}, ContextTokens{8192}, ContextStep{1024};

// Only one model stays loaded: a different file replaces it.
// Assignment releases the members in this order, and the first two use the model.
struct Loaded {
    mtmd::context_ptr Projector;
    llama_context_ptr Context;
    llama_model_ptr Model;
    std::filesystem::path File;
    Clock::time_point Used{};
};
std::mutex Lock, HearingLock;
Loaded Language;
std::unique_ptr<whisper_context, decltype([](whisper_context *context) { whisper_free(context); })> Hearing;
Clock::time_point HearingUsed{};
// The libraries' GPU device aborts if a model is still loaded when the process exits.
// The first model load creates the device, so register this after the load, for it to run before the device's own handler.
void FreeAtExit() {
    Language = {};
    Hearing.reset();
}

void Silent(ggml_log_level, const char *, void *) {}
llama_model_ptr ModelOf(const std::filesystem::path &file, bool vocabulary) {
    llama_log_set(Silent, nullptr);
    mtmd_log_set(Silent, nullptr);
    mtmd_helper_log_set(Silent, nullptr);
    llama_backend_init();
    auto params = llama_model_default_params();
    params.vocab_only = vocabulary;
    // Token embeddings are read from the file's mapping row by row, not whole at load: 0.05 s less for the same answers.
    params.lazy_mode = LLAMA_LAZY_MODE_ON;
    return llama_model_ptr{llama_model_load_from_file(file.c_str(), params)};
}
bool Load(std::string_view node, bool reads_images) {
    std::error_code failed;
    const auto file = std::filesystem::canonical(FileOf(node, ".gguf"), failed);
    if (failed) return false;
    if (Language.File != file) Language = {};
    if (!Language.Model) {
        Language.Model = ModelOf(file, false);
        if (!Language.Model) return false;
        Language.File = file;
        [[maybe_unused]] static const int registered = std::atexit(FreeAtExit);
    }
    if (reads_images && !Language.Projector) {
        auto params = mtmd_context_params_default();
        params.print_timings = false;
        Language.Projector.reset(mtmd_init_from_file(FileOf(node, ".mmproj").c_str(), Language.Model.get(), params));
        if (!Language.Projector) return false;
    }
    Language.Used = Clock::now();
    return true;
}
// An empty context for a prompt and its answer, or null if they are too long.
// A context's memory grows with its size, about 57 MB per 1,024 tokens, so it fits the prompt and is replaced for a longer one.
llama_context *ContextOf(size_t prompt_tokens) {
    const size_t tokens = prompt_tokens + AnswerTokens;
    if (tokens > ContextTokens) return nullptr;
    auto &context = Language.Context;
    if (!context || llama_n_ctx(context.get()) < tokens) {
        context.reset();
        auto params = llama_context_default_params();
        params.n_ctx = params.n_batch = uint32_t(tokens + ContextStep - 1u) / ContextStep * ContextStep;
        context.reset(llama_init_from_model(Language.Model.get(), params));
    }
    if (context) llama_memory_clear(llama_get_memory(context.get()), true);
    return context.get();
}

std::optional<std::string> PromptFor(std::string_view node, std::string_view prompt, std::string_view key, std::string_view value) {
    auto text = File::ReadAsString(FileOf(node, ".prompt"));
    if (!text) return {};
    // Replace the key first, so that its text inside the prompt is not replaced.
    for (const auto &[from, to] : {std::pair{key, value}, std::pair{std::string_view{"{prompt}"}, prompt}}) {
        if (const auto at = text->find(from); at != std::string::npos) text->replace(at, from.size(), to);
    }
    return std::move(*text);
}
std::vector<llama_token> Tokenized(const llama_model_ptr &model, std::string_view text, bool add_special, bool special) {
    std::vector<llama_token> tokens(text.size() + 8u);
    const auto count = llama_tokenize(llama_model_get_vocab(model.get()), text.data(), int32_t(text.size()), tokens.data(), int32_t(tokens.size()), add_special, special);
    tokens.resize(size_t(std::max(count, 0)));
    return tokens;
}
} // namespace

std::optional<std::string> Answer(std::string_view node, std::string_view prompt, int32_t seed, std::span<const std::byte> rgba, Extent2D extent) {
    const std::scoped_lock lock{Lock};
    const bool reads_image = !rgba.empty();
    const auto text = PromptFor(node, prompt, "{image}", reads_image ? mtmd_default_marker() : "");
    if (!text || !Load(node, reads_image)) return {};
    llama_context *context{};
    if (reads_image) {
        std::vector<unsigned char> rgb(size_t(extent.Width) * extent.Height * 3u);
        for (size_t i = 0u; i < rgb.size(); ++i) rgb[i] = static_cast<unsigned char>(rgba[i / 3u * 4u + i % 3u]);
        const mtmd::bitmap bitmap{extent.Width, extent.Height, rgb.data()};
        const mtmd::input_chunks chunks{mtmd_input_chunks_init()};
        const mtmd_input_text input{text->c_str(), text->size(), true, true};
        const mtmd_bitmap *bitmaps[]{bitmap.ptr.get()};
        llama_pos past = 0;
        if (mtmd_tokenize(Language.Projector.get(), chunks.ptr.get(), &input, bitmaps, 1u) != 0) return {};
        context = ContextOf(mtmd_helper_get_n_tokens(chunks.ptr.get()));
        if (!context || mtmd_helper_eval_chunks(Language.Projector.get(), context, chunks.ptr.get(), 0, 0, int32_t(llama_n_batch(context)), true, &past) != 0) return {};
    } else {
        auto tokens = Tokenized(Language.Model, *text, true, true);
        context = tokens.empty() ? nullptr : ContextOf(tokens.size());
        if (!context || llama_decode(context, llama_batch_get_one(tokens.data(), int32_t(tokens.size()))) != 0) return {};
    }

    const llama_sampler_ptr sampler{llama_sampler_chain_init(llama_sampler_chain_default_params())};
    for (auto *step : {llama_sampler_init_top_k(seed == 0 ? 1 : 40), llama_sampler_init_top_p(.95f, 1u), llama_sampler_init_temp(.8f), llama_sampler_init_dist(uint32_t(seed))}) llama_sampler_chain_add(sampler.get(), step);
    const auto *vocab = llama_model_get_vocab(Language.Model.get());
    std::string answer;
    for (uint32_t i = 0u; i < AnswerTokens; ++i) {
        auto token = llama_sampler_sample(sampler.get(), context, -1);
        if (llama_vocab_is_eog(vocab, token)) break;
        char piece[256];
        const auto length = llama_token_to_piece(vocab, token, piece, sizeof piece, 0, false);
        if (length > 0) answer.append(piece, size_t(length));
        if (llama_decode(context, llama_batch_get_one(&token, 1)) != 0) return {};
    }
    return Trimmed(answer);
}

std::vector<int32_t> Tokens(std::string_view node, std::string_view prompt, std::string_view key, std::string_view value, bool special) {
    const auto text = PromptFor(node, prompt, key, value);
    if (!text) return {};
    const std::scoped_lock lock{Lock};
    // Never freed: a vocabulary is a few megabytes.
    static auto &vocabularies = *new std::map<std::filesystem::path, llama_model_ptr>;
    auto &vocabulary = vocabularies[FileOf(node, ".vocab.gguf")];
    if (!vocabulary) vocabulary = ModelOf(FileOf(node, ".vocab.gguf"), true);
    return vocabulary ? Tokenized(vocabulary, *text, false, special) : std::vector<int32_t>{};
}

std::optional<std::string> HeardText(std::span<const float> samples) {
    const std::scoped_lock lock{HearingLock};
    if (!Hearing) {
        whisper_log_set(Silent, nullptr);
        // The library's devices, including the GPU, are separate libraries.
        ggml_backend_load_all();
        Hearing.reset(whisper_init_from_file_with_params(FileOf("speech2text", ".ggml").c_str(), whisper_context_default_params()));
        if (!Hearing) return {};
        [[maybe_unused]] static const int registered = std::atexit(FreeAtExit);
    }
    auto params = whisper_full_default_params(WHISPER_SAMPLING_GREEDY);
    params.print_progress = params.print_realtime = params.print_timestamps = params.print_special = false;
    params.language = "auto";
    params.suppress_nst = true;
    if (whisper_full(Hearing.get(), params, samples.data(), int(samples.size())) != 0) return {};
    std::string text;
    for (int segment = 0; segment < whisper_full_n_segments(Hearing.get()); ++segment) text += whisper_full_get_segment_text(Hearing.get(), segment);
    HearingUsed = Clock::now();
    return Trimmed(text);
}

void ReleaseIdleModels() {
    if (const std::unique_lock lock{Lock, std::try_to_lock}; lock && Clock::now() - Language.Used > IdleTime) Language = {};
    if (const std::unique_lock lock{HearingLock, std::try_to_lock}; lock && Clock::now() - HearingUsed > IdleTime) Hearing.reset();
}
} // namespace ml
