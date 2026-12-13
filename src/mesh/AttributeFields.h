#pragma once
#include "gpu/AttributeField.h"

#include <cstdint>
#include <functional>
#include <optional>
#include <span>
#include <string_view>
#include <vector>

namespace state {
struct Registry;
} // namespace state
namespace mtl {
struct ComputeChain;
} // namespace mtl
struct MeshStore;
struct MeshPipelines;

// Reduce onto live output elements using the source attribute type.
void RecordDomainConversion(const MeshStore &, const MeshPipelines &, mtl::ComputeChain &, uint32_t source, uint32_t output, DomainReduction);

// Normalize vertex angle defect (Gaussian) or length-weighted signed dihedrals (mean) by a third of the incident triangle area.
enum class CurvatureKind : uint8_t { Gaussian,
                                     Mean };
// Write Float vertex curvature from the rendered triangulation with zero contribution from open edges.
void RecordCurvature(const MeshStore &, const MeshPipelines &, mtl::ComputeChain &, uint32_t output, CurvatureKind);
// Mark edges with fewer than two faces or their incident vertices or faces in a Boolean attribute.
void RecordBoundary(const MeshStore &, const MeshPipelines &, mtl::ComputeChain &, uint32_t output);
// Grow or shrink the Boolean seed by `steps` adjacency rings on the same domain.
void RecordAdjacent(const MeshStore &, const MeshPipelines &, mtl::ComputeChain &, uint32_t seed, uint32_t output, bool more, uint32_t steps);
// Mark components containing a seed and call `then` after convergence.
void RecordComponents(const MeshStore &, const MeshPipelines &, mtl::ComputeChain &, uint32_t seed, uint32_t output, FieldAdjacency, std::function<void()> then);
// Mark elements whose vertices all match the plane test in a new Boolean attribute.
// Return none for a zero normal or duplicate name.
std::optional<uint32_t> PlaneSideField(state::Registry &, uint32_t id, AttributeDomain, vec3 point, vec3 normal, PlaneSideKind, float tolerance, std::string_view name);
// Require a nonzero normal and Boolean output.
void RecordPlaneSide(const MeshStore &, const MeshPipelines &, mtl::ComputeChain &, uint32_t output, vec3 point, vec3 normal, PlaneSideKind, float tolerance);
// Label each component by the smallest handle reachable through listed elements.
// With parity, shift the handle left and store shortest-path parity in the low bit.
std::vector<uint32_t> ComponentLabels(const MeshStore &, const MeshPipelines &, uint32_t id, Element domain, std::span<const uint32_t> handles, FieldAdjacency, bool parity = false);
// Call `then` with labels after the first round without changes.
void RecordComponentLabels(const MeshStore &, const MeshPipelines &, mtl::ComputeChain &, uint32_t id, Element domain, std::span<const uint32_t> handles, FieldAdjacency, bool parity, std::function<void(std::vector<uint32_t>)> then);
