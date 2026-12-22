#pragma once

#include "gpu/Element.h"
#include "gpu/MeshElementBlock.h"
#include "gpu/SlotOffset.h"
#include <variant>
#include <vector>

// Sorted canonical handles, where an empty domain selects nothing.
struct GeometrySelection {
    std::vector<uint32_t> Vertices, Edges, Faces;
    const std::vector<uint32_t> &Get(Element element) const {
        switch (element) {
            case Element::Vertex: return Vertices;
            case Element::Edge: return Edges;
            case Element::Face: return Faces;
            default: throw std::invalid_argument("Geometry selection requires an element domain.");
        }
    }
};

// One bit per element of a 256-element canonical block.
using SelectionBlock = std::array<uint32_t, MeshElementBlockWords>;
template<typename T> struct BufferArena;

// Allocate and initialize mask block First + b for each owned block b.
// Ignore bits outside owned elements.
struct SelectionMasks {
    const BufferArena<SelectionBlock> *Arena;
    uint32_t First{};
};
struct GeometryMasks {
    SelectionMasks Vertices, Edges, Faces;
    SelectionMasks Get(Element element) const {
        switch (element) {
            case Element::Vertex: return Vertices;
            case Element::Edge: return Edges;
            case Element::Face: return Faces;
            default: throw std::invalid_argument("Geometry masks require an element domain.");
        }
    }
};
using SelectionSource = std::variant<GeometrySelection, GeometryMasks>;

struct Mesh;
struct MeshStore;
GeometrySelection AllHandles(const Mesh &);
// The mask words of canonical handle h start at word Offset + h / 32 of the binding.
SlotOffset MaskBinding(SelectionMasks);
std::vector<uint32_t> ReadMasks(const MeshStore &, uint32_t id, Element, SelectionMasks);
GeometrySelection ReadMasks(const MeshStore &, uint32_t id, const GeometryMasks &);
// Snapshot the live masked handles at construction or use explicit lists.
// Masks fill only `domain` when it names one.
class SelectedHandles {
public:
    SelectedHandles(const MeshStore &, uint32_t id, const SelectionSource &, Element domain = Element::None);
    const GeometrySelection &operator*() const { return Lists ? *Lists : Read; }
    const GeometrySelection *operator->() const { return &**this; }

private:
    const GeometrySelection *Lists;
    GeometrySelection Read;
};
