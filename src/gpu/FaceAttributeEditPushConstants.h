#pragma once
#include "gpu/ConnectivityRef.h"
#include "gpu/ElementWork.h"
#include "gpu/NamedAttributeRef.h"

struct FaceAttributeEditPushConstants {
    ConnectivityRef Connectivity;
    ElementWork Faces;
    NamedAttributeRef Attribute, Tangents;
    uint32_t Components, Count, Operation;
};
