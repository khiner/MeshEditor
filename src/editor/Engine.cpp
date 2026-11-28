#include "editor/Engine.h"
#include "editor/AudioIntegration.h"
#include "metal/Gpu.h"
#include "viewport/Viewport.h"

Engine::Engine(mtl::Gpu &gpu, bool audio) : Audio(audio) {
    gpu.emplace<mtl::Context>();
    R.Resources.borrow(gpu);
    P = std::make_unique<project::Project>(R);
    InitEngine(R);
    P->TrackStores();
    if (Audio) InitAudioSystem(R);
    SetupDocument(R);
}

Engine::~Engine() {
    const mtl::Context::TeardownScope teardown{R.Resources.get<const mtl::Context>()};
    WaitForRender(R);
    if (Audio) DeinitAudioSystem(R);
    P.reset();
    DeinitViewport(R);
}
