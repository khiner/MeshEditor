#pragma once

#include "project/store/Hash.h"

#include <mutex>
#include <span>

namespace ml {
// What a model read from the last clip it was given, so that another text or speech in the same voice does not read the voice's clip again.
// Each call in the code has a `read` of its own type, and so its own clip.
auto LastRead(std::span<const float> samples, auto &&read) {
    static std::mutex lock;
    static store::Hash128 last{};
    static decltype(read()) value;
    const auto clip = store::HashBytes(std::as_bytes(samples));
    const std::scoped_lock held{lock};
    // An empty value is a failure, and is not kept.
    if (value.empty() || last != clip) value = read(), last = clip;
    return value;
}
} // namespace ml
