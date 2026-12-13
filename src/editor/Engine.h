#pragma once

#include "metal/Gpu.h"
#include "project/Project.h"
#include "state/Registry.h"

struct Engine {
    state::Registry R;
    std::unique_ptr<project::Project> P;
    bool Audio;

    Engine(mtl::Gpu &, bool audio);
    ~Engine();
};
