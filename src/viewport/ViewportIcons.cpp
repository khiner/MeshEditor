#include "viewport/ViewportIcons.h"
#include "metal/Gpu.h"

#include "state/Registry.h"

void LoadViewportIcons(state::Registry &r) {
    r.Resources.borrow(r.Resources.get<mtl::Gpu>().emplace<ViewportIcons>());
}
