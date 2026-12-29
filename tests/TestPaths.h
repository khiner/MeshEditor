#pragma once

#include "usd/SceneImport.h"

#include <atomic>
#include <fstream>
#include <map>
#include <span>
#include <sstream>
#include <unistd.h>

inline std::filesystem::path ShadersDir(const char *argv0) {
    return std::filesystem::weakly_canonical(std::filesystem::path{argv0}).parent_path() / "shaders";
}

struct TestDir {
    std::filesystem::path Path;
    explicit TestDir(const char *name) : Path(std::filesystem::temp_directory_path() / name) {
        static std::atomic_uint32_t next{};
        Path += "." + std::to_string(getpid()) + "." + std::to_string(next.fetch_add(1));
        std::filesystem::remove_all(Path);
        std::filesystem::create_directories(Path);
    }
    ~TestDir() { std::filesystem::remove_all(Path); }
    operator const std::filesystem::path &() const { return Path; }
};

// Write text, and then the bytes.
inline void WriteFile(const std::filesystem::path &path, std::string_view text, std::span<const std::byte> bytes = {}) {
    std::filesystem::create_directories(path.parent_path());
    std::ofstream{path, std::ios::binary}.write(text.data(), std::streamsize(text.size())).write(reinterpret_cast<const char *>(bytes.data()), std::streamsize(bytes.size()));
}

// List unreferenced fixture stages in path order before corpus stages with additional content.
inline std::vector<std::filesystem::path> UsdDocumentStages(const std::filesystem::path &root) {
    std::map<std::filesystem::path, std::string> texts;
    for (const auto &entry : std::filesystem::directory_iterator{root / "tests/fixtures/usd"}) {
        const auto extension = entry.path().extension();
        if (!std::ranges::contains(usd::StageExtensions, extension.string())) continue;
        std::ostringstream text;
        text << std::ifstream{entry.path(), std::ios::binary}.rdbuf();
        texts.emplace(entry.path(), text.str());
    }
    std::vector<std::filesystem::path> stages;
    for (const auto &[path, _] : texts) {
        // A reference's asset path ends in the stage's name, after a directory or after its opening delimiter.
        const auto name = path.filename().string() + "@";
        const auto references = [&](const std::string &text) { return text.contains("/" + name) || text.contains("@" + name); };
        if (std::ranges::none_of(texts, [&](const auto &other) { return other.first != path && references(other.second); })) stages.push_back(path);
    }
    for (const auto *stage : {"external/usd-assets/test_assets/USDZ/RiggedSimple/RiggedSimple.usdz", "external/usd-museum/animation/characters/skinning/skinning.usda", "external/usd-museum/animation/keys/keys/keys.usda", "external/usd-museum/physics/motion/machine/parts/physics.usda", "external/usd-museum/lights/environment/dome/dome.usda", "external/usd-museum/geometry/volumes/volumes/volumes.usda"}) {
        stages.push_back(root / stage);
    }
    return stages;
}
