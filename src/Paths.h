#pragma once

#include <filesystem>

namespace Paths {
// Initialize once at startup with the read-only executable directory and writable per-user storage.
void Init(std::filesystem::path base, std::filesystem::path user_data);

const std::filesystem::path &Base();
std::filesystem::path MaterialX();
const std::filesystem::path &Res();
// Return the resolved parent of Res(), the repository root in a build.
const std::filesystem::path &Repo();
const std::filesystem::path &Shaders();
const std::filesystem::path &UserData();

const std::filesystem::path &Project();
void SetProject(std::filesystem::path dir);
} // namespace Paths
