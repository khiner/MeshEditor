#pragma once

#include "gpu/CornerClass.h"
#include "gpu/NamedAttributeRef.h"
#include "project/store/Hash.h"

// A key holds up to MaxExactWords of named attribute values and a 128-bit hash of longer ones.
constexpr uint32_t MaxExactWords{8};
// Vertex, class, face/sector identity, custom-normal corner identity and named attributes.
constexpr uint32_t MaxWeldKeyWords{4 + MaxExactWords};

// The bit of a mesh's vertex or corner attribute by its rank in name order. The last bit covers all beyond it.
inline uint32_t LodAttributeBit(uint32_t rank) { return 1u << std::min(rank, 31u); }

// A named vertex or corner attribute's values in words by handle, or bits for booleans.
struct AttributeWords {
    AttributeType Type;
    bool OnVertices;
    std::span<const uint32_t> Values;

    uint32_t Count() const { return AttributeComponents(Type); }
    uint32_t At(uint32_t handle, uint32_t component) const {
        return Type == AttributeType::Bool ? (Values[handle / 32u] >> (handle % 32u)) & 1u : Values[handle * Count() + component];
    }
};

struct CornerWeldSource {
    uint32_t CornerClassMode{InvalidOffset};
    ElementAttributeView<uint32_t> CornerSectors;
    NamedAttributeView<bool> SharpFaces;
    TriangleFaceView TriangleFaces;
    NamedAttributeView<vec2> CustomNormals;
    std::vector<AttributeWords> Attributes; // Every named vertex and corner attribute in name order
    bool MorphShadingAuthored{};
};

// Resolve draw corners to canonical handles once for direct meshlet access.
// Include the corner attributes selected by the primitive's LodAttributes in the key.
struct CornerWeldKey {
    CornerWeldKey(const CornerWeldSource &source, uint32_t first_corner, uint32_t attributes)
        : Source(source), FirstCorner(first_corner) {
        for (uint32_t i = 0; i < source.Attributes.size(); ++i) {
            if (attributes & LodAttributeBit(i)) (source.Attributes[i].OnVertices ? OnVertices : Named).push_back(source.Attributes[i]);
        }
        for (const auto &a : Named) NamedWords += a.Count();
        Words = 3u + (source.CustomNormals.empty() ? 0u : 1u) + (NamedWords > MaxExactWords ? 4u : NamedWords);
    }

    std::vector<AttributeWords> Named, OnVertices; // The selected corner and vertex attributes

    uint32_t WordCount() const { return Words; }

    // All-Face triangles omit the face ID because their primitive stores one common normal.
    bool FlatFaceTriangle(uint32_t triangle) const {
        if (Source.MorphShadingAuthored) return false;
        for (uint32_t c = 0; c < 3u; ++c) {
            const auto handle = Handle(triangle * 3u + c);
            if (ClassHandle(handle) != uint32_t(CornerClass::Face) || HasCustomNormal(handle)) return false;
        }
        return true;
    }

    // Index faces by corner arena address and layers by handle.
    uint32_t Address(uint32_t handle) const {
        const auto &table = Source.TriangleFaces.Corners.CornerTable;
        return table.empty() ? handle : Resolve<MeshElementBlockSize>(table, ElementHandle{handle}).Value();
    }

    uint32_t Handle(uint32_t corner) const {
        const auto global = FirstCorner + corner;
        return Source.TriangleFaces.Corners.Values.empty() ? global : Source.TriangleFaces.Corners[global];
    }

    // Distinct polygon frames may decode the same offsets differently.
    bool HasCustomNormal(uint32_t handle) const { return Source.CustomNormals.GetOr(handle, DerivedNormalOffset).x >= 0.f; }

    // Fill the first WordCount() words with the corner's key.
    // `flat_face` marks its triangle flat.
    void Write(uint32_t corner, uint32_t source_vertex, bool flat_face, std::array<uint32_t, MaxWeldKeyWords> &words) const {
        const auto handle = Handle(corner);
        words = {};
        words[0] = source_vertex;
        const uint32_t corner_class = ClassHandle(handle);
        words[2] = InvalidOffset;
        // Face identity must retain all 32 bits independently of the class tag.
        if (!flat_face && corner_class == uint32_t(CornerClass::Face)) {
            words[2] = Source.TriangleFaces.HalfedgeFaces[Address(handle)];
        }
        if (corner_class == uint32_t(CornerClass::Seam)) words[2] = Source.CornerSectors.GetOr(handle, InvalidOffset);
        words[1] = corner_class;
        uint32_t word = 3;
        if (!Source.CustomNormals.empty()) words[word++] = HasCustomNormal(handle) ? handle : InvalidOffset;
        if (NamedWords > MaxExactWords) {
            std::vector<uint32_t> values;
            values.reserve(NamedWords);
            for (const auto &a : Named)
                for (uint32_t c = 0; c < a.Count(); ++c) values.push_back(a.At(handle, c));
            const auto hash = std::bit_cast<std::array<uint32_t, 4>>(store::HashBytes(std::as_bytes(std::span{values})));
            for (const auto w : hash) words[word++] = w;
        } else {
            for (const auto &a : Named)
                for (uint32_t c = 0; c < a.Count(); ++c) words[word++] = a.At(handle, c);
        }
        assert(word == Words);
    }

private:
    uint32_t ClassHandle(uint32_t handle) const {
        if (Source.CornerClassMode == uint32_t(CornerClassMode::UniformFace)) return uint32_t(CornerClass::Face);
        if (Source.CornerClassMode == uint32_t(CornerClassMode::UniformVertex)) return uint32_t(CornerClass::Vertex);
        if (Source.SharpFaces.GetOr(Source.TriangleFaces.HalfedgeFaces[Address(handle)])) return uint32_t(CornerClass::Face);
        return uint32_t(Source.CornerSectors.GetOr(handle, InvalidOffset) == InvalidOffset ? CornerClass::Vertex : CornerClass::Seam);
    }

    const CornerWeldSource &Source;
    uint32_t FirstCorner, NamedWords{}, Words{};
};
