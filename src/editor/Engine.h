#pragma once

#include "metal/Gpu.h"
#include "project/Project.h"
#include "state/Registry.h"

// A scene with its project and engine, plus the audio system when requested, torn down in reverse.
struct Engine {
    state::Registry R;
    std::unique_ptr<project::Project> P;
    bool Audio;

    Engine(mtl::Gpu &, bool audio);
    ~Engine();
};
