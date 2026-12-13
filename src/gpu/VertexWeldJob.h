#pragma once

#include "gpu/SlotOffset.h"

// Vertex handles equal position indices in dense weld jobs.
// Flags contain one mark per vertex plus a terminator for exclusive-scan index generation.
struct VertexWeldJob {
    // Position range used as the first weld-key channel and compacted output.
    SlotOffset Positions DEFAULT();
    // Corner array remapped to welded indices.
    SlotOffset Corners DEFAULT();
    // Index skin joints and weights by handle with SkinGroups entries per vertex, or InvalidSlot without skin.
    SlotOffset Skin DEFAULT();
    uint32_t SkinGroups DEFAULT();
    // Index morph position and normal deltas by handle or use InvalidSlot without morph targets.
    SlotOffset Morph DEFAULT();
    uint32_t TargetCount DEFAULT();
    // Stage three-word morph tangent deltas by target or use InvalidOffset without authored tangents.
    uint32_t TangentOffset DEFAULT(InvalidOffset);
    uint32_t Count DEFAULT();
    uint32_t CornerCount DEFAULT();
    uint32_t KeepLooseVertices DEFAULT(1u);
    uint32_t TableOffset DEFAULT();
    uint32_t TableMask DEFAULT();
    uint32_t SlotOffset DEFAULT();
    uint32_t FlagsOffset DEFAULT();
    uint32_t BlockOffset DEFAULT();
    uint32_t BlockCount DEFAULT();
    uint32_t RemapOffset DEFAULT();
    uint32_t RepsOffset DEFAULT();
    // Stage welded channels to prevent in-place compaction from overwriting unread source data.
    uint32_t CompactOffset DEFAULT();
    // Word stride of one staged welded vertex across all vertex-domain channels.
    uint32_t RecordWords DEFAULT();
};
