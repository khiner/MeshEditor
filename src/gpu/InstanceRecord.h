#pragma once

#include "gpu/Types.h"

// The palette uses 64-byte entries, leaving the high address bit available for the method.
GPU_CONSTANT uint32_t DualQuaternionBit = 0x80000000u;

struct InstanceRecord {
    uint32_t Mesh DEFAULT(InvalidOffset);
    uint32_t ObjectId DEFAULT();
    uint32_t ArmatureDeformOffset DEFAULT(InvalidOffset);
    uint32_t MorphWeightsOffset DEFAULT(InvalidOffset);
    // First blocks of the instance's pose.
    uint32_t FirstPositionBlock DEFAULT(InvalidOffset);
    uint32_t FirstNormalBlock DEFAULT(InvalidOffset);
    uint32_t FirstMorphNormalBlock DEFAULT(InvalidOffset);
    uint32_t FirstBoundsBlock DEFAULT(InvalidOffset);
    uint32_t MaterialOffset DEFAULT(InvalidOffset);
    uint32_t MaterialLodPinned DEFAULT();
    uint32_t ExcitedVertex DEFAULT(InvalidOffset);
};
