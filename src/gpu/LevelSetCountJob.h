#pragma once
#include "gpu/NamedAttributeRef.h"
#include "gpu/SlotOffset.h"

// Add crossing and triangle counts to two words at Counts with one thread per lattice point in JobTileThreads tiles.
// Read point v from vertex handle v of Values.
struct LevelSetCountJob {
    NamedAttributeRef Values DEFAULT();
    GpuArray<uint32_t, 3> Size DEFAULT();
    float Level DEFAULT();
    uint32_t Points DEFAULT();
    SlotOffset Counts DEFAULT();
};
