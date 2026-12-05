#pragma once

#include "gpu/Types.h"

struct Bc6hEncodePushConstants {
    // Whether the blocks hold signed values, which keep negative texels at half the precision.
    uint32_t Signed DEFAULT();
};
