#pragma once

#include <algorithm>

// Move one element to the target position and shift the intervening elements.
template<class Iterator> void MoveTo(Iterator from, Iterator to) {
    if (from < to) std::rotate(from, from + 1, to + 1);
    else if (from > to) std::rotate(to, from, from + 1);
}
