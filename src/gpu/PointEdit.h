#pragma once
#include "gpu/NamedAttributeRef.h"
#include "gpu/PointGeometry.h"
#include "gpu/SlotOffset.h"

enum class PointOp : uint32_t { Radius,
                                Tangent,
                                Reverse,
                                Delete,
                                Duplicate,
                                Split,
                                Connect,
                                Sample,
                                Sweep,
                                Join,
                                SelectStrands };

struct PointEdit {
    PointOp Op DEFAULT();
    SlotOffset Src DEFAULT(), Dst DEFAULT(), Mask DEFAULT(), Scratch DEFAULT();
    uint32_t Count DEFAULT(), Curves DEFAULT(), ResultCount DEFAULT();
    uint32_t Flags DEFAULT(), Prefix DEFAULT(), Starts DEFAULT(), Strands DEFAULT();
    uint32_t Order DEFAULT(), Keys DEFAULT(), Sort DEFAULT(), IdBits DEFAULT(), IdRanks DEFAULT();
    NamedAttributeRef Group DEFAULT(), Weight DEFAULT(), Copies DEFAULT();
    float Factor DEFAULT();
    numeric::vec3 Tangent DEFAULT();
    uint32_t PrefixWords DEFAULT(), Resolution DEFAULT(), Sides DEFAULT();
    uint32_t Centers DEFAULT(), Frames DEFAULT();
    uint32_t VertexSlot DEFAULT(), First DEFAULT(), Target DEFAULT(), Outgoing DEFAULT();
    SlotOffset Materials DEFAULT(), OutMaterials DEFAULT();
    NamedAttributeRef OutColor DEFAULT(), OutOpacity DEFAULT(); // A swept curve's color and opacity fields per vertex
    SlotOffset Faces DEFAULT(), Corners DEFAULT();
    uint32_t Selection DEFAULT(InvalidSlot), Hidden DEFAULT(InvalidSlot);
    uint32_t Blocks DEFAULT(), Roots DEFAULT(), Normals DEFAULT();
    uint32_t Attributes DEFAULT(), AttributeCount DEFAULT();
};

struct PointPart {
    SlotOffset Src DEFAULT(), Dst DEFAULT(), Scratch DEFAULT();
    uint32_t First DEFAULT(), Curve DEFAULT(), Count DEFAULT();
    uint32_t Order DEFAULT(), Missing DEFAULT();
};

struct PointIdMask {
    SlotOffset Data DEFAULT(), Bits DEFAULT(), Keys DEFAULT();
    uint32_t Controls DEFAULT(), Count DEFAULT(), Seen DEFAULT(), Fault DEFAULT();
};
