#include "ml/Models.h"

#include <cstdlib>

namespace ml {
namespace fs = std::filesystem;

namespace {
fs::path FolderOf(const char *variable, const char *name) {
    if (const char *folder = std::getenv(variable)) return folder;
    const char *home = std::getenv("HOME");
    return fs::path{home ? home : ""} / ".meshml" / name;
}

// The extensions of the files and folders a model needs. A model not listed needs `.mlx`.
constexpr struct {
    std::string_view Node;
    std::initializer_list<std::string_view> Extensions;
} Needed[]{
    {"audio-distort", {".mlmodelc"}},
    {"image-edit", {".mlx", ".prompt", ".vocab.gguf"}},
    {"image2mask", {".mlx", ".vocab"}},
    {"image2mesh", {".trellis"}},
    {"image2text", {".gguf", ".prompt"}},
    {"mesh2quads", {".mlx", ".extraction"}},
    {"mesh2rig", {".skintokens/libskintokens.dylib", ".skintokens/tokenrig.gguf"}},
    {"speech-clone", {".encode.mlx", ".speak.mlx", ".prompt", ".vocab.gguf", ".verbalis/libverbalis.dylib"}},
    {"speech-convert", {".read.mlx", ".speak.mlx"}},
    {"speech2face", {".sound.mlx", ".motion.mlx", ".claire.face", ".james.face", ".mark.face"}},
    {"speech2text", {".ggml", ".vad.ggml"}},
    {"text2image", {".mlx", ".prompt", ".vocab.gguf"}},
    {"text2material", {".mlx", ".vocab"}},
    {"text2motion", {".kimodo/libkimodo.dylib", ".kimodo/motion.gguf", ".kimodo/text.gguf", ".kimodo/tokenizer.gguf", ".kimodo/soma30.skeleton"}},
    {"text2music", {".mlx", ".prompt", ".vocab.gguf"}},
    {"text2musicstream", {".text.mlx", ".clip.mlx", ".style.mlx", ".start.mlx", ".frame.mlx", ".vocab", ".charsmap"}},
    {"text2sfx", {".mlx", ".prompt", ".vocab.gguf"}},
    {"text2speech", {".text.mlx", ".speech.mlx", ".vocab"}},
    {"text2text", {".gguf", ".prompt"}},
    {"video2motion", {".points.mlx", ".body.mlx", ".motion.mlx", ".skeleton"}},
};
} // namespace

// /var/empty is always empty, so a build without the model nodes finds no model installed.
fs::path ModelsFolder() { return ModelNodesBuilt ? FolderOf("MESHML_NODES", "nodes") : fs::path{"/var/empty/nodes"}; }
fs::path ResultsFolder() { return FolderOf("MESHML_RESULTS", "results"); }

fs::path FileOf(std::string_view node, std::string_view extension) { return ModelsFolder() / (std::string{node} + std::string{extension}); }
bool Installed(std::string_view node) {
    std::error_code failed;
    const auto exists = [&](std::string_view extension) { return fs::exists(FileOf(node, extension), failed); };
    for (const auto &[listed, extensions] : Needed) {
        if (listed == node) return std::ranges::all_of(extensions, exists);
    }
    return exists(".mlx");
}
} // namespace ml
