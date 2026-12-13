#pragma once

struct SoundVertexChanges {
    state::DirtySet Vertices; // An object's sound vertices were created or destroyed.
    state::DirtySet Updated, VertexForce;
};
