#pragma once

#include "usd/SceneImport.h"

#include <algorithm>
#include <atomic>
#include <filesystem>
#include <fstream>
#include <map>
#include <sstream>
#include <unistd.h>
#include <vector>

inline std::filesystem::path ShadersDir(const char *argv0) {
    return std::filesystem::weakly_canonical(std::filesystem::path{argv0}).parent_path() / "shaders";
}

struct TestDir {
    std::filesystem::path Path;
    explicit TestDir(const char *name) : Path(std::filesystem::temp_directory_path() / name) {
        static std::atomic_uint32_t next{};
        Path += "." + std::to_string(getpid()) + "." + std::to_string(next.fetch_add(1));
        std::filesystem::remove_all(Path);
    }
    ~TestDir() { std::filesystem::remove_all(Path); }
    operator const std::filesystem::path &() const { return Path; }
};

// The fixture stages of the source tree at `root` that no other fixture stage references, in path order, then the corpus stages whose documents hold what no fixture stage holds.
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
    for (const auto *stage : {"external/usd-assets/test_assets/USDZ/RiggedSimple/RiggedSimple.usdz", "external/usd-museum/animation/characters/skinning/skinning.usda", "external/usd-museum/animation/keys/keys/keys.usda", "external/usd-museum/physics/motion/machine/parts/physics.usda", "external/usd-museum/lights/environment/dome/dome.usda"}) {
        stages.push_back(root / stage);
    }
    return stages;
}
