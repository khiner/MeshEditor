#pragma once

#include <filesystem>
#include <functional>
#include <span>

// Present a native macOS file dialog and run its completion callback asynchronously on the main thread.
namespace FileDialog {
// Only a confirmed selection invokes the callback.
using OnPick = std::function<void(const std::filesystem::path &)>;

// Separate extensions with semicolons and omit dots, for example "gltf;glb".
void ShowOpen(const char *extensions, OnPick, bool directories = false);
// A null extensions argument permits names without an extension.
void ShowSave(const char *extensions, const std::filesystem::path &default_path, OnPick);
void ShowSaveUsd(std::function<void(const std::filesystem::path &, uint32_t preview_size)>);
void ShowPickFolder(OnPick);
// Wait for confirmation before replacing a file with a lossy export.
bool ConfirmReplace(const std::filesystem::path &, std::span<const std::string> problems);
} // namespace FileDialog
