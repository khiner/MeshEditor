#pragma once

#include <zpp_bits.h>

#include <span>

// An input archive over stored bytes, which fails on a container of more than 1 GiB.
inline auto StoredInput(std::span<const std::byte> bytes) { return zpp::bits::in{bytes, zpp::bits::alloc_limit<1u << 30>{}}; }
