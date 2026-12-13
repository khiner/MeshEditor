#pragma once

#include "gpu/Types.h"

struct Bc6hEncodePushConstants {
    // Signed encoding preserves negative texels at half precision.
    uint32_t Signed DEFAULT();
};
