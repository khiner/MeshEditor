#pragma once

#include <functional>
namespace state {
enum class Entity : uint32_t {};
// Encode the kind in the top bit and the generation above the slot bits.
// Derived IDs allow shorter generations because only Derived state references them.
inline constexpr uint32_t DerivedBit = 1u << 31u;
inline constexpr uint32_t DocumentSlotBits = 22, DerivedSlotBits = 26;
inline constexpr uint32_t GenerationCount = 1u << (31u - DocumentSlotBits), DerivedGenerationCount = 1u << (31u - DerivedSlotBits);
inline constexpr Entity Null = Entity{UINT32_MAX};
// Allocate document components on entity zero first after each Reset.
inline constexpr Entity Document = Entity{0};
constexpr uint32_t Integral(Entity e) { return uint32_t(e); }
constexpr bool IsDerived(Entity e) { return (Integral(e) & DerivedBit) != 0u; }
constexpr uint32_t SlotBits(bool derived) { return derived ? DerivedSlotBits : DocumentSlotBits; }
constexpr uint32_t EntitySlot(Entity e) { return Integral(e) & ((1u << SlotBits(IsDerived(e))) - 1u); }
constexpr uint32_t Generation(Entity e) { return (Integral(e) & ~DerivedBit) >> SlotBits(IsDerived(e)); }
// Interleave dense document and Derived indices in even and odd pages respectively.
inline constexpr uint32_t IndexPage = 32;
constexpr bool IsDerivedIndex(uint32_t index) { return index / IndexPage % 2u != 0u; }
constexpr uint32_t PageBits(uint32_t at, uint32_t count) { return (count == IndexPage ? ~0u : (1u << count) - 1u) << at; }
constexpr uint32_t KindSlot(uint32_t index) { return index / (2u * IndexPage) * IndexPage + index % IndexPage; }
constexpr uint32_t DocumentIndex(uint32_t slot) { return slot / IndexPage * 2u * IndexPage + slot % IndexPage; }
constexpr uint32_t DerivedIndex(uint32_t slot) { return DocumentIndex(slot) + IndexPage; }
constexpr uint32_t Index(Entity e) { return IsDerived(e) ? DerivedIndex(EntitySlot(e)) : DocumentIndex(EntitySlot(e)); }
constexpr Entity MakeEntity(uint32_t index, uint32_t generation) {
    const bool derived = IsDerivedIndex(index);
    return Entity{(derived ? DerivedBit : 0u) | generation << SlotBits(derived) | KindSlot(index)};
}
// Reserve the last Derived slot because its final generation equals Null.
inline constexpr uint32_t DocumentSlots = 1u << DocumentSlotBits, DerivedSlots = (1u << DerivedSlotBits) - 1u;
// An entity reference constrained to identities carrying Component.
template<typename Component> struct EntityRef {
    using ComponentType = Component;
    Entity Value{Null};
    bool operator==(const EntityRef &) const = default;
};
template<typename T> inline constexpr bool IsEntityRef = false;
template<typename C> inline constexpr bool IsEntityRef<EntityRef<C>> = true;
struct Registry;
} // namespace state
template<> struct std::hash<state::Entity> {
    size_t operator()(state::Entity e) const { return state::Integral(e); }
};
