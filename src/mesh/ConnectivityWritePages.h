#pragma once

#include "gpu/MeshConnectivityJob.h"
#include "state/Entity.h"

#include <span>

// Capture canonical pages for writable vertices, halfedges and faces before recording passes.
void CaptureConnectivityPrepareWrites(state::Registry &, uint32_t id, const MeshConnectivityJob &, std::span<const uint32_t> vertex_blocks, std::span<const uint32_t> halfedge_blocks, std::span<const uint32_t> face_blocks);
