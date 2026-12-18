#include "Paths.h"

#include <cstdlib>

namespace Paths {
namespace {
std::filesystem::path BaseDir;
std::filesystem::path ResDir;
std::filesystem::path RepoDir;
std::filesystem::path ShadersDir;
std::filesystem::path UserDataDir;
std::filesystem::path ProjectDir;
} // namespace

void Init(std::filesystem::path base, std::filesystem::path user_data) {
    BaseDir = std::move(base);
    ResDir = BaseDir / "res";
    std::error_code ec;
    RepoDir = std::filesystem::canonical(ResDir, ec).parent_path();
    ShadersDir = BaseDir / "shaders";
    UserDataDir = std::move(user_data);

    // USDKit resolves MaterialX nodes when it opens a stage, before our graph compiler sees them.
    constexpr auto key = "PXR_MTLX_STDLIB_SEARCH_PATHS";
    auto paths = std::filesystem::canonical(MaterialX()).string();
    if (const auto *extra = std::getenv(key); extra && *extra) paths.append(":").append(extra);
    setenv(key, paths.c_str(), 1);
}

const std::filesystem::path &Base() { return BaseDir; }
std::filesystem::path MaterialX() { return BaseDir / "materialx"; }
const std::filesystem::path &Res() { return ResDir; }
const std::filesystem::path &Repo() { return RepoDir; }
const std::filesystem::path &Shaders() { return ShadersDir; }
const std::filesystem::path &UserData() { return UserDataDir; }

const std::filesystem::path &Project() { return ProjectDir; }
void SetProject(std::filesystem::path dir) { ProjectDir = std::move(dir); }
} // namespace Paths
