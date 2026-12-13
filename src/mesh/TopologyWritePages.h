#pragma once

#include "gpu/MeshTopologyJob.h"
#include "mesh/GeometrySelection.h"
#include "state/Entity.h"

// Capture destination pages after allocation and attribute table setup but before GPU submission.
void CaptureTopologyEmitWrites(state::Registry &, uint32_t id, const MeshTopologyJob &, uint32_t triangle_count, std::span<const uint32_t> vertex_blocks, std::span<const uint32_t> face_blocks, const std::optional<GeometryMasks> &selection_output);
// Include edge ownership, attributes, hidden masks and output selection for retained and new blocks.
void CaptureTopologyEdgeWrites(state::Registry &, std::span<const uint32_t> edge_blocks, const std::optional<GeometryMasks> &selection_output);
// Allocate normal payloads before capturing the corner run and retained corners.
void CaptureTopologyNormalWrites(state::Registry &, uint32_t id, const MeshTopologyJob &, const BufferArena<uint32_t> &retained);
