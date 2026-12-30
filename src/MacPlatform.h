#pragma once

#include <filesystem>
#include <vector>

namespace CA {
class MetalLayer;
} // namespace CA

namespace MacPlatform {
void InitPaths();

struct Events {
    bool Quit{false};
    float ScrollX{0};
    float ScrollY{0};
    bool PreciseScrolling{false}; // Trackpad deltas scaled by 0.1
    double PressTime{}; // Host seconds of the primary pointer press
    float Magnification{0}; // Accumulated pinch magnification
    std::vector<std::filesystem::path> DroppedFiles;
};

class Window {
public:
    struct Impl;

    Window();
    ~Window();

    Window(const Window &) = delete;
    Window &operator=(const Window &) = delete;

    CA::MetalLayer *Layer() const;
    Events PollEvents();
    bool RenderProgress(const std::string &title);
    void Show();

    void *NativeView() const;
    void UpdateDrawableSize();
    // Content-view coordinates, with a top-left origin.
    void WarpCursor(float x, float y);

private:
    std::unique_ptr<Impl> Data;
};
} // namespace MacPlatform
