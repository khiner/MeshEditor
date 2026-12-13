#pragma once

// Retain one full eigenvector basis for the active object's matching Tet10 operator inputs.
struct ModalWarmStart {
    size_t OperatorHash{};
    fastfem::ModeBasis Basis{};
};
inline void Reset(ModalWarmStart &warm, state::Registry &) { warm = {}; }
