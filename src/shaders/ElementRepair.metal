#include "ConnectivityRead.metal"
#include "ElementWorkShared.metal"
#include "gpu/ElementRepairJob.h"

kernel void ElementRepairMark(JOB_TABLE_ARGS(ElementRepairJob)) {
    JOB_TILE_THREAD(job, slot, MeshElementBlockSize);
    uint handle = WorkElement(b, job.Work, slot);
    if (handle == InvalidOffset) return;
    const ConnectivityView view{b, job.Connectivity};
    const uint d = job.WorkDomain == 0u ? 0u : 1u;
    if (job.WorkDomain == 2u) handle = view.Edge(handle);
    if (handle >= max(job.Bound[d], job.OwnerBound[d])) return;
    const bool live = handle < job.Bound[d] && MaskBit(BindlessBuffer(uint, b, job.LiveSlot[d]), d == 0u ? view.VertexAddress(handle) : view.EdgeAddress(handle));
    const bool draws = live && (d == 0u ? view.Incoming(handle).y == 0u : view.HalfedgeFace(view.EdgeHalfedge(handle)) == InvalidOffset);
    uint owner = InvalidOffset;
    if (job.Owners[d].Slot != InvalidSlot && handle < job.OwnerBound[d]) owner = BindlessBuffer(uint, b, job.Owners[d].Slot)[job.Owners[d].Offset + handle];
    const bool owned = owner != InvalidOffset, erased = job.Erased != 0u;
    const auto mark = [&](uint words) { atomic_fetch_or_explicit(AtomicWord(ScratchOf(b, table).Run(words) + handle / 32u), 1u << (handle % 32u), memory_order_relaxed); };
    if (owned && (erased || !draws)) mark(job.Removed[d]);
    if (draws && (erased || !owned)) mark(job.Added[d]);
}
