#pragma once
#include "Bindless.metal"
#include "gpu/ElementWorkSeedJob.h"

// One 256-lane tile reads one block and returns each live element's handle in the job's range, or InvalidOffset.
inline uint MembershipElement(device const BindlessSet &b, ElementWorkSeedJob source, uint group, uint lane) {
    if (group >= source.BlockCount) return InvalidOffset;
    const uint block = source.BlockIds.Slot == InvalidSlot ? group : BindlessBuffer(uint,b,source.BlockIds.Slot)[source.BlockIds.Offset+group];
    const uint handle = block*MeshElementBlockSize+lane, address = source.Base+handle;
    if (handle < source.First || handle >= source.End || !MaskBit(BindlessBuffer(uint,b,source.LiveSlot),address)) return InvalidOffset;
    return source.SelectionSlot == InvalidSlot || MaskBit(BindlessBuffer(uint,b,source.SelectionSlot),address) ? handle : InvalidOffset;
}
